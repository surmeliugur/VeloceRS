use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use super::{
    AppState, CanonicalContentBlock, CanonicalMessage, CanonicalRequest, CanonicalResponse,
    CanonicalRole, CanonicalTool, CanonicalToolCall, SseChannelStream, StopReason, StreamEvent,
};

/// OpenAI `/v1/models` yanıt öğesi.
#[derive(Debug, Clone, Serialize)]
pub struct ModelObject {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: &'static str,
}

/// OpenAI `/v1/models` liste yanıtı.
#[derive(Debug, Clone, Serialize)]
pub struct ModelListResponse {
    pub object: &'static str,
    pub data: Vec<ModelObject>,
}

/// OpenAI `/v1/chat/completions` istek şeması.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    pub messages: Vec<OpenAiMessage>,
    pub tools: Option<Vec<OpenAiTool>>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub stream: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OpenAiToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiTool {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: OpenAiFunctionDef,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiFunctionDef {
    pub name: String,
    pub description: Option<String>,
    #[serde(default = "default_schema")]
    pub parameters: Value,
}

fn default_schema() -> Value {
    json!({"type": "object", "properties": {}})
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: OpenAiFunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiFunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: OpenAiUsage,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: OpenAiMessage,
    pub finish_reason: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

/// OpenAI isteğini iç standart `CanonicalRequest` biçimine dönüştürür.
pub fn to_canonical(req: ChatCompletionRequest, default_model: &str) -> CanonicalRequest {
    let model = req
        .model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| default_model.to_string());

    let messages = req
        .messages
        .into_iter()
        .map(|msg| {
            let role = match msg.role.as_str() {
                "system" => CanonicalRole::System,
                "assistant" => CanonicalRole::Assistant,
                "tool" => CanonicalRole::Tool,
                _ => CanonicalRole::User,
            };

            let mut content = Vec::new();
            let text = extract_text(msg.content.as_ref());

            if role == CanonicalRole::Tool {
                content.push(CanonicalContentBlock::ToolResult {
                    tool_use_id: msg.tool_call_id.unwrap_or_default(),
                    content: text,
                    is_error: false,
                });
            } else if !text.is_empty() {
                content.push(CanonicalContentBlock::Text(text));
            }

            if let Some(calls) = msg.tool_calls {
                for call in calls {
                    let args: Value = serde_json::from_str(&call.function.arguments)
                        .unwrap_or(Value::String(call.function.arguments));
                    content.push(CanonicalContentBlock::ToolUse(CanonicalToolCall {
                        id: call.id,
                        name: call.function.name,
                        arguments: args,
                    }));
                }
            }

            CanonicalMessage { role, content }
        })
        .collect();

    let tools = req
        .tools
        .unwrap_or_default()
        .into_iter()
        .map(|t| CanonicalTool {
            name: t.function.name,
            description: t.function.description,
            input_schema: t.function.parameters,
        })
        .collect();

    CanonicalRequest {
        model,
        messages,
        tools,
        max_tokens: req.max_tokens,
        temperature: req.temperature,
        stream: req.stream.unwrap_or(false),
    }
}

/// İç standart `CanonicalResponse` yanıtını OpenAI JSON biçimine dönüştürür.
pub fn from_canonical(resp: CanonicalResponse) -> ChatCompletionResponse {
    let mut text_parts = Vec::new();
    let mut tool_calls = Vec::new();

    for block in resp.content {
        match block {
            CanonicalContentBlock::Text(t) => text_parts.push(t),
            CanonicalContentBlock::ToolUse(tc) => {
                let arguments = serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into());
                tool_calls.push(OpenAiToolCall {
                    id: tc.id,
                    kind: "function".to_string(),
                    function: OpenAiFunctionCall {
                        name: tc.name,
                        arguments,
                    },
                });
            }
            CanonicalContentBlock::ToolResult { .. } => {}
        }
    }

    let content = if text_parts.is_empty() {
        None
    } else {
        Some(Value::String(text_parts.join("\n")))
    };

    let finish_reason = match resp.stop_reason {
        StopReason::ToolUse => "tool_calls",
        StopReason::MaxTokens => "length",
        StopReason::EndTurn => "stop",
    };

    let created = unix_now();
    ChatCompletionResponse {
        id: resp.id,
        object: "chat.completion",
        created,
        model: resp.model,
        choices: vec![ChatChoice {
            index: 0,
            message: OpenAiMessage {
                role: "assistant".to_string(),
                content,
                tool_calls: if tool_calls.is_empty() {
                    None
                } else {
                    Some(tool_calls)
                },
                tool_call_id: None,
            },
            finish_reason,
        }],
        usage: OpenAiUsage {
            prompt_tokens: resp.usage.input_tokens,
            completion_tokens: resp.usage.output_tokens,
            total_tokens: resp.usage.input_tokens + resp.usage.output_tokens,
        },
    }
}

fn extract_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|item| {
                if item.get("type").and_then(Value::as_str) == Some("text") {
                    item.get("text").and_then(Value::as_str)
                } else {
                    item.as_str()
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// `GET /v1/models` işleyicisi.
pub async fn list_models(State(state): State<Arc<AppState>>) -> Json<ModelListResponse> {
    let created = unix_now();
    let data = state
        .backend
        .list_models()
        .into_iter()
        .map(|id| ModelObject {
            id,
            object: "model",
            created,
            owned_by: "velocers",
        })
        .collect();

    Json(ModelListResponse {
        object: "list",
        data,
    })
}

fn format_sse_frame(payload: &Value) -> Option<String> {
    serde_json::to_string(payload)
        .ok()
        .map(|s| format!("data: {s}\n\n"))
}

/// Canlı `StreamEvent` kanalını gerçek zamanlı OpenAI `chat.completion.chunk` SSE akışına çevirir.
fn spawn_openai_sse_stream(
    mut events: mpsc::Receiver<StreamEvent>,
    default_model: String,
    state: Arc<AppState>,
    started: Instant,
) -> Body {
    let (tx, rx) = mpsc::channel::<Result<String, Infallible>>(32);

    tokio::spawn(async move {
        let created = unix_now();
        let mut id = "chatcmpl_velocers".to_string();
        let mut model = default_model;
        let mut sent_role = false;
        let mut sent_finish = false;
        let mut streamed_chars = 0usize;
        let mut recorded_usage = false;

        while let Some(ev) = events.recv().await {
            match ev {
                StreamEvent::Start {
                    id: ev_id,
                    model: ev_model,
                } => {
                    if !ev_id.is_empty() {
                        id = ev_id;
                    }
                    if !ev_model.is_empty() {
                        model = ev_model;
                    }
                    if !sent_role {
                        sent_role = true;
                        let chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": { "role": "assistant", "content": "" },
                                "finish_reason": Value::Null
                            }]
                        });
                        if let Some(frame) = format_sse_frame(&chunk)
                            && tx.send(Ok(frame)).await.is_err()
                        {
                            return;
                        }
                    }
                }
                StreamEvent::TextDelta(text) => {
                    streamed_chars = streamed_chars.saturating_add(text.chars().count());
                    if !sent_role {
                        sent_role = true;
                        let role_chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": { "role": "assistant", "content": "" },
                                "finish_reason": Value::Null
                            }]
                        });
                        if let Some(frame) = format_sse_frame(&role_chunk)
                            && tx.send(Ok(frame)).await.is_err()
                        {
                            return;
                        }
                    }
                    let chunk = json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": { "content": text },
                            "finish_reason": Value::Null
                        }]
                    });
                    if let Some(frame) = format_sse_frame(&chunk)
                        && tx.send(Ok(frame)).await.is_err()
                    {
                        return;
                    }
                }
                StreamEvent::ReasoningDelta(text) => {
                    streamed_chars = streamed_chars.saturating_add(text.chars().count());
                    if !sent_role {
                        sent_role = true;
                        let role_chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": { "role": "assistant", "content": "" },
                                "finish_reason": Value::Null
                            }]
                        });
                        if let Some(frame) = format_sse_frame(&role_chunk)
                            && tx.send(Ok(frame)).await.is_err()
                        {
                            return;
                        }
                    }
                    let chunk = json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": { "reasoning_content": text },
                            "finish_reason": Value::Null
                        }]
                    });
                    if let Some(frame) = format_sse_frame(&chunk)
                        && tx.send(Ok(frame)).await.is_err()
                    {
                        return;
                    }
                }
                StreamEvent::ToolCallStart {
                    index,
                    id: call_id,
                    name,
                } => {
                    if !sent_role {
                        sent_role = true;
                        let role_chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": { "role": "assistant" },
                                "finish_reason": Value::Null
                            }]
                        });
                        if let Some(frame) = format_sse_frame(&role_chunk)
                            && tx.send(Ok(frame)).await.is_err()
                        {
                            return;
                        }
                    }
                    let chunk = json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": index,
                                    "id": call_id,
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": ""
                                    }
                                }]
                            },
                            "finish_reason": Value::Null
                        }]
                    });
                    if let Some(frame) = format_sse_frame(&chunk)
                        && tx.send(Ok(frame)).await.is_err()
                    {
                        return;
                    }
                }
                StreamEvent::ToolCallArgsDelta {
                    index,
                    arguments_delta,
                } => {
                    let chunk = json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": index,
                                    "function": {
                                        "arguments": arguments_delta
                                    }
                                }]
                            },
                            "finish_reason": Value::Null
                        }]
                    });
                    if let Some(frame) = format_sse_frame(&chunk)
                        && tx.send(Ok(frame)).await.is_err()
                    {
                        return;
                    }
                }
                StreamEvent::Finish { stop_reason, usage } => {
                    sent_finish = true;
                    let effective_out = if usage.output_tokens > 0 {
                        usage.output_tokens
                    } else {
                        (streamed_chars / 4).max(1) as u32
                    };
                    state.record_completion(effective_out, started.elapsed());
                    recorded_usage = true;
                    let finish_reason = match stop_reason {
                        StopReason::ToolUse => "tool_calls",
                        StopReason::MaxTokens => "length",
                        StopReason::EndTurn => "stop",
                    };
                    let chunk = json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason
                        }],
                        "usage": {
                            "prompt_tokens": usage.input_tokens,
                            "completion_tokens": usage.output_tokens,
                            "total_tokens": usage.input_tokens + usage.output_tokens
                        }
                    });
                    if let Some(frame) = format_sse_frame(&chunk) {
                        let _ = tx.send(Ok(frame)).await;
                    }
                }
                StreamEvent::Error(msg) => {
                    let chunk = json!({
                        "error": {
                            "message": msg,
                            "type": "server_error"
                        }
                    });
                    if let Some(frame) = format_sse_frame(&chunk) {
                        let _ = tx.send(Ok(frame)).await;
                    }
                    break;
                }
            }
        }

        if !recorded_usage && streamed_chars > 0 {
            let est = (streamed_chars / 4).max(1) as u32;
            state.record_completion(est, started.elapsed());
        }

        if !sent_finish {
            let chunk = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop"
                }]
            });
            if let Some(frame) = format_sse_frame(&chunk) {
                let _ = tx.send(Ok(frame)).await;
            }
        }

        let _ = tx.send(Ok("data: [DONE]\n\n".to_string())).await;
    });

    Body::from_stream(SseChannelStream::new(rx))
}

/// `POST /v1/chat/completions` işleyicisi.
pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Response, (StatusCode, Json<Value>)> {
    let started = Instant::now();
    let stream = req.stream.unwrap_or(false);
    let canonical = to_canonical(req, &state.default_model);

    if stream {
        let model_fallback = canonical.model.clone();
        let events = state
            .backend
            .stream_complete(canonical)
            .await
            .map_err(|err| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({
                        "error": {
                            "message": err.to_string(),
                            "type": "server_error"
                        }
                    })),
                )
            })?;

        let body = spawn_openai_sse_stream(events, model_fallback, Arc::clone(&state), started);
        let resp = Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
            .header(header::CACHE_CONTROL, "no-cache")
            .header(header::CONNECTION, "keep-alive")
            .body(body)
            .map_err(|err| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({
                        "error": {
                            "message": err.to_string(),
                            "type": "server_error"
                        }
                    })),
                )
            })?;
        return Ok(resp);
    }

    let response = state.backend.complete(canonical).await.map_err(|err| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "error": {
                    "message": err.to_string(),
                    "type": "server_error"
                }
            })),
        )
    })?;

    state.record_completion(response.usage.output_tokens, started.elapsed());
    Ok(Json(from_canonical(response)).into_response())
}

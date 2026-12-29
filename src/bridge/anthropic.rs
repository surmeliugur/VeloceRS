use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;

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

/// Anthropic `/v1/messages` istek şeması (Claude Code CLI / Desktop uyumlu).
#[derive(Debug, Clone, Deserialize)]
pub struct MessagesRequest {
    pub model: Option<String>,
    #[serde(default)]
    pub system: Option<Value>,
    pub messages: Vec<AnthropicMessage>,
    pub tools: Option<Vec<AnthropicTool>>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub stream: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: AnthropicContent,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum AnthropicContent {
    Text(String),
    Blocks(Vec<AnthropicRequestBlock>),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicRequestBlock {
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        #[serde(default)]
        content: Option<Value>,
        #[serde(default)]
        is_error: Option<bool>,
    },
    #[serde(other)]
    Unsupported,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicTool {
    pub name: String,
    pub description: Option<String>,
    #[serde(default = "default_input_schema")]
    pub input_schema: Value,
}

fn default_input_schema() -> Value {
    json!({"type": "object", "properties": {}})
}

/// Anthropic `/v1/messages` yanıt şeması.
#[derive(Debug, Clone, Serialize)]
pub struct MessagesResponse {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub role: &'static str,
    pub content: Vec<AnthropicResponseBlock>,
    pub model: String,
    pub stop_reason: &'static str,
    pub stop_sequence: Option<String>,
    pub usage: AnthropicUsage,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicResponseBlock {
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct AnthropicUsage {
    pub input_tokens: u32,
    pub output_tokens: u32,
}

/// Anthropic isteğini (system prompt, mesaj blokları ve `tools` şeması dahil)
/// iç standart `CanonicalRequest` biçimine dönüştürür.
pub fn to_canonical(req: MessagesRequest, default_model: &str) -> CanonicalRequest {
    let model = req
        .model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| default_model.to_string());

    let mut messages = Vec::new();

    if let Some(system_val) = req.system {
        let system_text = extract_system_text(&system_val);
        if !system_text.is_empty() {
            messages.push(CanonicalMessage {
                role: CanonicalRole::System,
                content: vec![CanonicalContentBlock::Text(system_text)],
            });
        }
    }

    for msg in req.messages {
        let role = match msg.role.as_str() {
            "assistant" => CanonicalRole::Assistant,
            _ => CanonicalRole::User,
        };

        let content = match msg.content {
            AnthropicContent::Text(t) => vec![CanonicalContentBlock::Text(t)],
            AnthropicContent::Blocks(blocks) => blocks
                .into_iter()
                .filter_map(|b| match b {
                    AnthropicRequestBlock::Text { text } => Some(CanonicalContentBlock::Text(text)),
                    AnthropicRequestBlock::ToolUse { id, name, input } => {
                        Some(CanonicalContentBlock::ToolUse(CanonicalToolCall {
                            id,
                            name,
                            arguments: input,
                        }))
                    }
                    AnthropicRequestBlock::ToolResult {
                        tool_use_id,
                        content,
                        is_error,
                    } => Some(CanonicalContentBlock::ToolResult {
                        tool_use_id,
                        content: extract_tool_result_text(content.as_ref()),
                        is_error: is_error.unwrap_or(false),
                    }),
                    AnthropicRequestBlock::Unsupported => None,
                })
                .collect(),
        };

        messages.push(CanonicalMessage { role, content });
    }

    let tools = req
        .tools
        .unwrap_or_default()
        .into_iter()
        .map(|t| CanonicalTool {
            name: t.name,
            description: t.description,
            input_schema: t.input_schema,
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

/// İç standart `CanonicalResponse` yanıtını Anthropic `/v1/messages` JSON biçimine dönüştürür.
pub fn from_canonical(resp: CanonicalResponse) -> MessagesResponse {
    let content = resp
        .content
        .into_iter()
        .filter_map(|block| match block {
            CanonicalContentBlock::Text(text) => Some(AnthropicResponseBlock::Text { text }),
            CanonicalContentBlock::ToolUse(tc) => Some(AnthropicResponseBlock::ToolUse {
                id: tc.id,
                name: tc.name,
                input: tc.arguments,
            }),
            CanonicalContentBlock::ToolResult { .. } => None,
        })
        .collect();

    let stop_reason = match resp.stop_reason {
        StopReason::ToolUse => "tool_use",
        StopReason::MaxTokens => "max_tokens",
        StopReason::EndTurn => "end_turn",
    };

    MessagesResponse {
        id: resp.id,
        kind: "message",
        role: "assistant",
        content,
        model: resp.model,
        stop_reason,
        stop_sequence: None,
        usage: AnthropicUsage {
            input_tokens: resp.usage.input_tokens,
            output_tokens: resp.usage.output_tokens,
        },
    }
}

fn extract_system_text(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(items) => items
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

fn extract_tool_result_text(val: Option<&Value>) -> String {
    match val {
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
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

fn format_anthropic_event(event: &str, payload: &Value) -> Option<String> {
    serde_json::to_string(payload)
        .ok()
        .map(|text| format!("event: {event}\ndata: {text}\n\n"))
}

/// Canlı `StreamEvent` kanalını gerçek zamanlı Anthropic `/v1/messages` SSE olaylarına çevirir.
fn spawn_anthropic_sse_stream(
    mut events: mpsc::Receiver<StreamEvent>,
    default_model: String,
    state: Arc<AppState>,
    started: Instant,
) -> Body {
    let (tx, rx) = mpsc::channel::<Result<String, Infallible>>(32);

    tokio::spawn(async move {
        let mut msg_id = "msg_velocers".to_string();
        let mut model = default_model;
        let mut started_msg = false;
        let mut next_block_idx = 0usize;
        let mut active_thinking_block: Option<usize> = None;
        let mut active_text_block: Option<usize> = None;
        let mut tool_block_map: HashMap<usize, usize> = HashMap::new();
        let mut open_tool_blocks: Vec<usize> = Vec::new();
        let mut final_stop_reason = "end_turn";
        let mut final_output_tokens = 0u32;
        let mut streamed_chars = 0usize;

        let ensure_started = |started: &mut bool, id: &str, model: &str| -> Option<String> {
            if *started {
                return None;
            }
            *started = true;
            format_anthropic_event(
                "message_start",
                &json!({
                    "type": "message_start",
                    "message": {
                        "id": id,
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": model,
                        "stop_reason": Value::Null,
                        "stop_sequence": Value::Null,
                        "usage": {
                            "input_tokens": 0,
                            "output_tokens": 0
                        }
                    }
                }),
            )
        };

        while let Some(ev) = events.recv().await {
            match ev {
                StreamEvent::Start { id, model: m } => {
                    if !id.is_empty() {
                        msg_id = id;
                    }
                    if !m.is_empty() {
                        model = m;
                    }
                    if let Some(frame) = ensure_started(&mut started_msg, &msg_id, &model)
                        && tx.send(Ok(frame)).await.is_err()
                    {
                        return;
                    }
                }
                StreamEvent::TextDelta(text) => {
                    streamed_chars = streamed_chars.saturating_add(text.chars().count());
                    if let Some(frame) = ensure_started(&mut started_msg, &msg_id, &model)
                        && tx.send(Ok(frame)).await.is_err()
                    {
                        return;
                    }
                    if let Some(think_idx) = active_thinking_block.take()
                        && let Some(frame) = format_anthropic_event(
                            "content_block_stop",
                            &json!({ "type": "content_block_stop", "index": think_idx }),
                        )
                        && tx.send(Ok(frame)).await.is_err()
                    {
                        return;
                    }
                    let idx = match active_text_block {
                        Some(i) => i,
                        None => {
                            let i = next_block_idx;
                            next_block_idx += 1;
                            active_text_block = Some(i);
                            if let Some(frame) = format_anthropic_event(
                                "content_block_start",
                                &json!({
                                    "type": "content_block_start",
                                    "index": i,
                                    "content_block": { "type": "text", "text": "" }
                                }),
                            ) && tx.send(Ok(frame)).await.is_err()
                            {
                                return;
                            }
                            i
                        }
                    };
                    if let Some(frame) = format_anthropic_event(
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": { "type": "text_delta", "text": text }
                        }),
                    ) && tx.send(Ok(frame)).await.is_err()
                    {
                        return;
                    }
                }
                StreamEvent::ReasoningDelta(thinking) => {
                    streamed_chars = streamed_chars.saturating_add(thinking.chars().count());
                    if let Some(frame) = ensure_started(&mut started_msg, &msg_id, &model)
                        && tx.send(Ok(frame)).await.is_err()
                    {
                        return;
                    }
                    let idx = match active_thinking_block {
                        Some(i) => i,
                        None => {
                            let i = next_block_idx;
                            next_block_idx += 1;
                            active_thinking_block = Some(i);
                            if let Some(frame) = format_anthropic_event(
                                "content_block_start",
                                &json!({
                                    "type": "content_block_start",
                                    "index": i,
                                    "content_block": { "type": "thinking", "thinking": "" }
                                }),
                            ) && tx.send(Ok(frame)).await.is_err()
                            {
                                return;
                            }
                            i
                        }
                    };
                    if let Some(frame) = format_anthropic_event(
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": { "type": "thinking_delta", "thinking": thinking }
                        }),
                    ) && tx.send(Ok(frame)).await.is_err()
                    {
                        return;
                    }
                }
                StreamEvent::ToolCallStart { index, id, name } => {
                    if let Some(frame) = ensure_started(&mut started_msg, &msg_id, &model)
                        && tx.send(Ok(frame)).await.is_err()
                    {
                        return;
                    }
                    if let Some(think_idx) = active_thinking_block.take()
                        && let Some(frame) = format_anthropic_event(
                            "content_block_stop",
                            &json!({ "type": "content_block_stop", "index": think_idx }),
                        )
                        && tx.send(Ok(frame)).await.is_err()
                    {
                        return;
                    }
                    if let Some(text_idx) = active_text_block.take()
                        && let Some(frame) = format_anthropic_event(
                            "content_block_stop",
                            &json!({
                                "type": "content_block_stop",
                                "index": text_idx
                            }),
                        )
                        && tx.send(Ok(frame)).await.is_err()
                    {
                        return;
                    }
                    let block_idx = next_block_idx;
                    next_block_idx += 1;
                    tool_block_map.insert(index, block_idx);
                    open_tool_blocks.push(block_idx);

                    if let Some(frame) = format_anthropic_event(
                        "content_block_start",
                        &json!({
                            "type": "content_block_start",
                            "index": block_idx,
                            "content_block": {
                                "type": "tool_use",
                                "id": id,
                                "name": name,
                                "input": {}
                            }
                        }),
                    ) && tx.send(Ok(frame)).await.is_err()
                    {
                        return;
                    }
                }
                StreamEvent::ToolCallArgsDelta {
                    index,
                    arguments_delta,
                } => {
                    if let Some(&block_idx) = tool_block_map.get(&index)
                        && let Some(frame) = format_anthropic_event(
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": block_idx,
                                "delta": {
                                    "type": "input_json_delta",
                                    "partial_json": arguments_delta
                                }
                            }),
                        )
                        && tx.send(Ok(frame)).await.is_err()
                    {
                        return;
                    }
                }
                StreamEvent::Finish { stop_reason, usage } => {
                    final_stop_reason = match stop_reason {
                        StopReason::ToolUse => "tool_use",
                        StopReason::MaxTokens => "max_tokens",
                        StopReason::EndTurn => "end_turn",
                    };
                    final_output_tokens = usage.output_tokens;
                }
                StreamEvent::Error(msg) => {
                    if let Some(frame) = format_anthropic_event(
                        "error",
                        &json!({
                            "type": "error",
                            "error": {
                                "type": "api_error",
                                "message": msg
                            }
                        }),
                    ) {
                        let _ = tx.send(Ok(frame)).await;
                    }
                    return;
                }
            }
        }

        let effective_out = if final_output_tokens > 0 {
            final_output_tokens
        } else if streamed_chars > 0 {
            (streamed_chars / 4).max(1) as u32
        } else {
            0
        };
        if effective_out > 0 {
            state.record_completion(effective_out, started.elapsed());
        }

        if let Some(frame) = ensure_started(&mut started_msg, &msg_id, &model) {
            let _ = tx.send(Ok(frame)).await;
        }
        if let Some(think_idx) = active_thinking_block.take()
            && let Some(frame) = format_anthropic_event(
                "content_block_stop",
                &json!({ "type": "content_block_stop", "index": think_idx }),
            )
        {
            let _ = tx.send(Ok(frame)).await;
        }
        if let Some(text_idx) = active_text_block.take()
            && let Some(frame) = format_anthropic_event(
                "content_block_stop",
                &json!({ "type": "content_block_stop", "index": text_idx }),
            )
        {
            let _ = tx.send(Ok(frame)).await;
        }
        for block_idx in open_tool_blocks {
            if let Some(frame) = format_anthropic_event(
                "content_block_stop",
                &json!({ "type": "content_block_stop", "index": block_idx }),
            ) {
                let _ = tx.send(Ok(frame)).await;
            }
        }
        if let Some(frame) = format_anthropic_event(
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": final_stop_reason,
                    "stop_sequence": Value::Null
                },
                "usage": {
                    "output_tokens": final_output_tokens
                }
            }),
        ) {
            let _ = tx.send(Ok(frame)).await;
        }
        if let Some(frame) = format_anthropic_event("message_stop", &json!({ "type": "message_stop" }))
        {
            let _ = tx.send(Ok(frame)).await;
        }
    });

    Body::from_stream(SseChannelStream::new(rx))
}

/// `POST /v1/messages` işleyicisi.
pub async fn messages(
    State(state): State<Arc<AppState>>,
    Json(req): Json<MessagesRequest>,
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
                        "type": "error",
                        "error": {
                            "type": "api_error",
                            "message": err.to_string()
                        }
                    })),
                )
            })?;

        let body = spawn_anthropic_sse_stream(events, model_fallback, Arc::clone(&state), started);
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
                        "type": "error",
                        "error": {
                            "type": "api_error",
                            "message": err.to_string()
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
                "type": "error",
                "error": {
                    "type": "api_error",
                    "message": err.to_string()
                }
            })),
        )
    })?;

    state.record_completion(response.usage.output_tokens, started.elapsed());
    Ok(Json(from_canonical(response)).into_response())
}

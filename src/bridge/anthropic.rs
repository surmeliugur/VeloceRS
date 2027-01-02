use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;

use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use super::{
    AppState, BridgeCapabilities, BridgeInputError, CanonicalContentBlock, CanonicalMessage,
    CanonicalRequest, CanonicalResponse, CanonicalRole, CanonicalTool, CanonicalToolCall,
    SseChannelStream, StopReason, StreamEvent,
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
    Blocks(Vec<Value>),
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
/// `image`, `audio`, `document` ve bilinmeyen tüm bloklar sessizce atılmaz;
/// açık `BridgeInputError` döndürülür.
pub fn to_canonical(
    req: MessagesRequest,
    default_model: &str,
    caps: BridgeCapabilities,
) -> Result<CanonicalRequest, BridgeInputError> {
    let model = req
        .model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| default_model.to_string());

    let mut messages = Vec::new();

    if let Some(system_val) = req.system {
        let system_text = extract_system_text_strict(&system_val, caps)?;
        if !system_text.is_empty() {
            messages.push(CanonicalMessage {
                role: CanonicalRole::System,
                content: vec![CanonicalContentBlock::Text(system_text)],
            });
        }
    }

    for (msg_idx, msg) in req.messages.into_iter().enumerate() {
        let role = match msg.role.as_str() {
            "assistant" => CanonicalRole::Assistant,
            _ => CanonicalRole::User,
        };

        let content = match msg.content {
            AnthropicContent::Text(t) => vec![CanonicalContentBlock::Text(t)],
            AnthropicContent::Blocks(blocks) => {
                let mut parsed_blocks = Vec::with_capacity(blocks.len());
                for (blk_idx, block) in blocks.into_iter().enumerate() {
                    let loc = format!("messages[{msg_idx}].content[{blk_idx}]");
                    let obj = block.as_object().ok_or_else(|| {
                        BridgeInputError::invalid_block(
                            &loc,
                            "Anthropic içerik bloğu {'type': ...} nesnesi olmalı",
                        )
                    })?;
                    let block_type = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
                        BridgeInputError::invalid_block(
                            &loc,
                            "içerik bloğu geçerli bir string 'type' alanı içermeli",
                        )
                    })?;
                    match block_type {
                        "text" => {
                            let text =
                                obj.get("text").and_then(Value::as_str).ok_or_else(|| {
                                    BridgeInputError::invalid_block(
                                        &loc,
                                        "text bloğu geçerli bir string 'text' alanı içermeli",
                                    )
                                })?;
                            parsed_blocks.push(CanonicalContentBlock::Text(text.to_string()));
                        }
                        "tool_use" => {
                            let id = obj.get("id").and_then(Value::as_str).ok_or_else(|| {
                                BridgeInputError::invalid_block(
                                    &loc,
                                    "tool_use bloğu string 'id' alanı içermeli",
                                )
                            })?;
                            let name =
                                obj.get("name").and_then(Value::as_str).ok_or_else(|| {
                                    BridgeInputError::invalid_block(
                                        &loc,
                                        "tool_use bloğu string 'name' alanı içermeli",
                                    )
                                })?;
                            let input = obj.get("input").cloned().ok_or_else(|| {
                                BridgeInputError::invalid_block(
                                    &loc,
                                    "tool_use bloğu 'input' alanı içermeli",
                                )
                            })?;
                            parsed_blocks.push(CanonicalContentBlock::ToolUse(CanonicalToolCall {
                                id: id.to_string(),
                                name: name.to_string(),
                                arguments: input,
                            }));
                        }
                        "tool_result" => {
                            let tool_use_id = obj
                                .get("tool_use_id")
                                .and_then(Value::as_str)
                                .ok_or_else(|| {
                                    BridgeInputError::invalid_block(
                                        &loc,
                                        "tool_result bloğu string 'tool_use_id' alanı içermeli",
                                    )
                                })?;
                            let is_error = obj
                                .get("is_error")
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                            let content_loc = format!("{loc}.content");
                            let content = extract_tool_result_text_strict(
                                obj.get("content"),
                                &content_loc,
                                caps,
                            )?;
                            parsed_blocks.push(CanonicalContentBlock::ToolResult {
                                tool_use_id: tool_use_id.to_string(),
                                content,
                                is_error,
                            });
                        }
                        other => {
                            return Err(BridgeInputError::unsupported_content_block(
                                "Anthropic",
                                other,
                                &loc,
                                caps,
                            ));
                        }
                    }
                }
                parsed_blocks
            }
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

    Ok(CanonicalRequest {
        model,
        messages,
        tools,
        max_tokens: req.max_tokens,
        temperature: req.temperature,
        stream: req.stream.unwrap_or(false),
    })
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

fn extract_text_array_strict(
    items: &[Value],
    location_prefix: &str,
    caps: BridgeCapabilities,
) -> Result<String, BridgeInputError> {
    let mut parts = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let loc = format!("{location_prefix}[{idx}]");
        match item {
            Value::String(s) => parts.push(s.as_str()),
            Value::Object(obj) => match obj.get("type").and_then(Value::as_str) {
                Some("text") => {
                    let text = obj.get("text").and_then(Value::as_str).ok_or_else(|| {
                        BridgeInputError::invalid_block(
                            &loc,
                            "text bloğu geçerli bir string 'text' alanı içermeli",
                        )
                    })?;
                    parts.push(text);
                }
                Some(other) => {
                    return Err(BridgeInputError::unsupported_content_block(
                        "Anthropic",
                        other,
                        &loc,
                        caps,
                    ));
                }
                None => {
                    return Err(BridgeInputError::invalid_block(
                        &loc,
                        "içerik bloğu geçerli bir string 'type' alanı içermeli",
                    ));
                }
            },
            _ => {
                return Err(BridgeInputError::invalid_block(
                    &loc,
                    "içerik bloğu string veya {'type': ...} nesnesi olmalı",
                ));
            }
        }
    }
    Ok(parts.join("\n"))
}

fn extract_system_text_strict(
    val: &Value,
    caps: BridgeCapabilities,
) -> Result<String, BridgeInputError> {
    match val {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(items) => extract_text_array_strict(items, "system", caps),
        _ => Err(BridgeInputError::invalid_block(
            "system",
            "system alanı string, blok dizisi veya null olmalı",
        )),
    }
}

fn extract_tool_result_text_strict(
    val: Option<&Value>,
    location: &str,
    caps: BridgeCapabilities,
) -> Result<String, BridgeInputError> {
    match val {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(items)) => extract_text_array_strict(items, location, caps),
        Some(Value::Object(obj)) => {
            if let Some(block_type) = obj.get("type").and_then(Value::as_str)
                && block_type != "text"
            {
                return Err(BridgeInputError::unsupported_content_block(
                    "Anthropic",
                    block_type,
                    location,
                    caps,
                ));
            }
            Err(BridgeInputError::invalid_block(
                location,
                "tool_result content nesnesi desteklenmiyor; string veya blok dizisi kullanın",
            ))
        }
        Some(_) => Err(BridgeInputError::invalid_block(
            location,
            "tool_result content alanı string, blok dizisi veya null olmalı",
        )),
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
    traffic_id: u64,
) -> Body {
    let (tx, rx) = mpsc::channel::<Result<String, Infallible>>(32);

    tokio::spawn(async move {
        let mut msg_id = "msg_velocers".to_string();
        let mut model = default_model;
        let mut started_msg = false;
        let mut next_block_idx = 0usize;
        let mut active_thinking_block: Option<usize> = None;
        let mut active_text_block: Option<usize> = None;
        let mut active_tool_block: Option<usize> = None;
        let mut tool_block_map: HashMap<usize, usize> = HashMap::new();
        let mut final_stop_reason = "end_turn";
        let mut final_output_tokens = 0u32;
        let mut final_input_tokens: Option<u32> = None;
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
                    state
                        .traffic
                        .record_ttft(traffic_id, started.elapsed().as_secs_f64() * 1000.0);
                    state.traffic.append_text_preview(traffic_id, &text);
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
                    if let Some(tool_idx) = active_tool_block.take()
                        && let Some(frame) = format_anthropic_event(
                            "content_block_stop",
                            &json!({ "type": "content_block_stop", "index": tool_idx }),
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
                    state
                        .traffic
                        .record_ttft(traffic_id, started.elapsed().as_secs_f64() * 1000.0);
                    streamed_chars = streamed_chars.saturating_add(thinking.chars().count());
                    if let Some(frame) = ensure_started(&mut started_msg, &msg_id, &model)
                        && tx.send(Ok(frame)).await.is_err()
                    {
                        return;
                    }
                    if let Some(text_idx) = active_text_block.take()
                        && let Some(frame) = format_anthropic_event(
                            "content_block_stop",
                            &json!({ "type": "content_block_stop", "index": text_idx }),
                        )
                        && tx.send(Ok(frame)).await.is_err()
                    {
                        return;
                    }
                    if let Some(tool_idx) = active_tool_block.take()
                        && let Some(frame) = format_anthropic_event(
                            "content_block_stop",
                            &json!({ "type": "content_block_stop", "index": tool_idx }),
                        )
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
                    state
                        .traffic
                        .record_ttft(traffic_id, started.elapsed().as_secs_f64() * 1000.0);
                    state.traffic.record_tool_call_start(traffic_id, &id, &name);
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
                    if let Some(prev_tool_idx) = active_tool_block.take()
                        && let Some(frame) = format_anthropic_event(
                            "content_block_stop",
                            &json!({
                                "type": "content_block_stop",
                                "index": prev_tool_idx
                            }),
                        )
                        && tx.send(Ok(frame)).await.is_err()
                    {
                        return;
                    }
                    let block_idx = next_block_idx;
                    next_block_idx += 1;
                    tool_block_map.insert(index, block_idx);
                    active_tool_block = Some(block_idx);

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
                    state.traffic.append_tool_call_args_by_index(
                        traffic_id,
                        index,
                        &arguments_delta,
                    );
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
                    final_input_tokens = Some(usage.input_tokens);
                    final_output_tokens = usage.output_tokens;
                }
                StreamEvent::Error(msg) => {
                    state.traffic.finish_request(
                        traffic_id,
                        "error",
                        500,
                        final_input_tokens,
                        if streamed_chars > 0 {
                            Some((streamed_chars / 4).max(1) as u32)
                        } else {
                            None
                        },
                        started.elapsed().as_secs_f64() * 1000.0,
                        Some(msg.clone()),
                    );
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
        let elapsed = started.elapsed();
        if effective_out > 0 {
            state.record_completion(effective_out, elapsed);
        }
        if state.traffic.is_streaming(traffic_id) {
            state.traffic.finish_request(
                traffic_id,
                "completed",
                200,
                final_input_tokens,
                Some(effective_out),
                elapsed.as_secs_f64() * 1000.0,
                None,
            );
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
        if let Some(block_idx) = active_tool_block.take()
            && let Some(frame) = format_anthropic_event(
                "content_block_stop",
                &json!({ "type": "content_block_stop", "index": block_idx }),
            )
        {
            let _ = tx.send(Ok(frame)).await;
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
        if let Some(frame) =
            format_anthropic_event("message_stop", &json!({ "type": "message_stop" }))
        {
            let _ = tx.send(Ok(frame)).await;
        }
    });

    Body::from_stream(SseChannelStream::new(rx))
}

fn backend_error_response(err: anyhow::Error) -> Response {
    if err
        .downcast_ref::<crate::bridge::PromptTooLongError>()
        .is_some()
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": err.to_string()
                }
            })),
        )
            .into_response();
    }

    if err
        .downcast_ref::<crate::bridge::BackendOverloadedError>()
        .is_some()
    {
        return Response::builder()
            .status(StatusCode::SERVICE_UNAVAILABLE)
            .header(header::RETRY_AFTER, "1")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "type": "error",
                    "error": {
                        "type": "overloaded_error",
                        "message": err.to_string()
                    }
                })
                .to_string(),
            ))
            .unwrap_or_else(|_| StatusCode::SERVICE_UNAVAILABLE.into_response());
    }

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
        .into_response()
}

fn invalid_request_response(err: BridgeInputError) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": err.message
            }
        })),
    )
        .into_response()
}

fn extract_last_user_preview(messages: &[CanonicalMessage]) -> String {
    messages
        .iter()
        .rev()
        .filter(|m| m.role == CanonicalRole::User)
        .find_map(|m| {
            m.content.iter().find_map(|b| match b {
                CanonicalContentBlock::Text(t) if !t.trim().is_empty() => Some(t.clone()),
                _ => None,
            })
        })
        .unwrap_or_default()
}

/// `POST /v1/messages` işleyicisi.
pub async fn messages(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<MessagesRequest>,
) -> Result<Response, Response> {
    let started = Instant::now();
    let stream = req.stream.unwrap_or(false);
    let backend = state.active_backend();
    let active_model = state.active_model_id();
    let agent = super::runtime::detect_agent_from_headers(&headers, "anthropic");
    let canonical = match to_canonical(req, &active_model, backend.capabilities()) {
        Ok(c) => c,
        Err(err) => {
            let tid = state.traffic.start_request(
                agent,
                "anthropic",
                "/v1/messages",
                &active_model,
                stream,
                0,
                0,
                "",
            );
            state.traffic.finish_request(
                tid,
                "error",
                400,
                None,
                None,
                started.elapsed().as_secs_f64() * 1000.0,
                Some(err.message.clone()),
            );
            return Err(invalid_request_response(err));
        }
    };

    let prompt_preview = extract_last_user_preview(&canonical.messages);
    let traffic_id = state.traffic.start_request(
        agent,
        "anthropic",
        "/v1/messages",
        &canonical.model,
        stream,
        canonical.messages.len(),
        canonical.tools.len(),
        &prompt_preview,
    );

    if stream {
        let model_fallback = canonical.model.clone();
        let events = match backend.stream_complete(canonical).await {
            Ok(ev) => ev,
            Err(err) => {
                let status_code = if err
                    .downcast_ref::<crate::bridge::BackendOverloadedError>()
                    .is_some()
                {
                    503
                } else {
                    500
                };
                state.traffic.finish_request(
                    traffic_id,
                    "error",
                    status_code,
                    None,
                    None,
                    started.elapsed().as_secs_f64() * 1000.0,
                    Some(err.to_string()),
                );
                return Err(backend_error_response(err));
            }
        };

        let body = spawn_anthropic_sse_stream(
            events,
            model_fallback,
            Arc::clone(&state),
            started,
            traffic_id,
        );
        let resp = Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
            .header(header::CACHE_CONTROL, "no-cache")
            .header(header::CONNECTION, "keep-alive")
            .body(body)
            .map_err(|err| backend_error_response(anyhow::Error::new(err)))?;
        return Ok(resp);
    }

    let response = match backend.complete(canonical).await {
        Ok(r) => r,
        Err(err) => {
            let status_code = if err
                .downcast_ref::<crate::bridge::BackendOverloadedError>()
                .is_some()
            {
                503
            } else {
                500
            };
            state.traffic.finish_request(
                traffic_id,
                "error",
                status_code,
                None,
                None,
                started.elapsed().as_secs_f64() * 1000.0,
                Some(err.to_string()),
            );
            return Err(backend_error_response(err));
        }
    };

    let elapsed = started.elapsed();
    for block in &response.content {
        match block {
            CanonicalContentBlock::Text(t) => state.traffic.append_text_preview(traffic_id, t),
            CanonicalContentBlock::ToolUse(tc) => {
                let args = serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into());
                state
                    .traffic
                    .record_tool_call_complete(traffic_id, &tc.id, &tc.name, &args);
            }
            CanonicalContentBlock::ToolResult { .. } => {}
        }
    }
    state.traffic.finish_request(
        traffic_id,
        "completed",
        200,
        Some(response.usage.input_tokens),
        Some(response.usage.output_tokens),
        elapsed.as_secs_f64() * 1000.0,
        None,
    );
    state.record_completion(response.usage.output_tokens, elapsed);
    Ok(Json(from_canonical(response)).into_response())
}

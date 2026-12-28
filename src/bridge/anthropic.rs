use std::sync::Arc;

use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    AppState, CanonicalContentBlock, CanonicalMessage, CanonicalRequest, CanonicalResponse,
    CanonicalRole, CanonicalTool, CanonicalToolCall, StopReason,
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

/// `CanonicalResponse` çıktısını Anthropic `/v1/messages` SSE akışına dönüştürür.
pub fn to_sse_body(resp: &CanonicalResponse) -> String {
    let mut out = String::new();

    let push_event = |buf: &mut String, event: &str, payload: &Value| {
        if let Ok(text) = serde_json::to_string(payload) {
            buf.push_str("event: ");
            buf.push_str(event);
            buf.push('\n');
            buf.push_str("data: ");
            buf.push_str(&text);
            buf.push_str("\n\n");
        }
    };

    push_event(
        &mut out,
        "message_start",
        &json!({
            "type": "message_start",
            "message": {
                "id": resp.id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": resp.model,
                "stop_reason": Value::Null,
                "stop_sequence": Value::Null,
                "usage": {
                    "input_tokens": resp.usage.input_tokens,
                    "output_tokens": 0
                }
            }
        }),
    );

    let mut block_idx = 0usize;
    for block in &resp.content {
        match block {
            CanonicalContentBlock::Text(text) => {
                push_event(
                    &mut out,
                    "content_block_start",
                    &json!({
                        "type": "content_block_start",
                        "index": block_idx,
                        "content_block": { "type": "text", "text": "" }
                    }),
                );
                push_event(
                    &mut out,
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": block_idx,
                        "delta": { "type": "text_delta", "text": text }
                    }),
                );
                push_event(
                    &mut out,
                    "content_block_stop",
                    &json!({
                        "type": "content_block_stop",
                        "index": block_idx
                    }),
                );
                block_idx += 1;
            }
            CanonicalContentBlock::ToolUse(tc) => {
                push_event(
                    &mut out,
                    "content_block_start",
                    &json!({
                        "type": "content_block_start",
                        "index": block_idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": {}
                        }
                    }),
                );
                let partial_json =
                    serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into());
                push_event(
                    &mut out,
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": block_idx,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": partial_json
                        }
                    }),
                );
                push_event(
                    &mut out,
                    "content_block_stop",
                    &json!({
                        "type": "content_block_stop",
                        "index": block_idx
                    }),
                );
                block_idx += 1;
            }
            CanonicalContentBlock::ToolResult { .. } => {}
        }
    }

    let stop_reason = match resp.stop_reason {
        StopReason::ToolUse => "tool_use",
        StopReason::MaxTokens => "max_tokens",
        StopReason::EndTurn => "end_turn",
    };

    push_event(
        &mut out,
        "message_delta",
        &json!({
            "type": "message_delta",
            "delta": {
                "stop_reason": stop_reason,
                "stop_sequence": Value::Null
            },
            "usage": {
                "output_tokens": resp.usage.output_tokens
            }
        }),
    );

    push_event(&mut out, "message_stop", &json!({ "type": "message_stop" }));
    out
}

/// `POST /v1/messages` işleyicisi.
pub async fn messages(
    State(state): State<Arc<AppState>>,
    Json(req): Json<MessagesRequest>,
) -> Result<Response, (StatusCode, Json<Value>)> {
    let stream = req.stream.unwrap_or(false);
    let canonical = to_canonical(req, &state.default_model);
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

    if stream {
        let sse = to_sse_body(&response);
        let resp = Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
            .header(header::CACHE_CONTROL, "no-cache")
            .header(header::CONNECTION, "keep-alive")
            .body(Body::from(sse))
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

    Ok(Json(from_canonical(response)).into_response())
}

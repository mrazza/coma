//! Methods to convert between internal COMA data types and ACP API types.

const std = @import("std");
const common = @import("common");
const agent = @import("agent");
const llm = @import("llm");
const agent_api = @import("agent_api.zig");
const client_api = @import("client_api.zig");
const shared_api = @import("shared_api.zig");

const Allocator = std.mem.Allocator;

/// Result of translating ACP `McpServer` wire entries to `agent.types.McpServerConfig`.
pub const McpServerConversionResult = union(enum) {
    ok: []const agent.types.McpServerConfig,
    unsupported_transport: client_api.McpServerType,
};

/// Converts ACP `client_api.McpServer` wire entries into `agent.types.McpServerConfig` entries
/// allocated inside `arena`.
///
/// Validates all entries up front; if any entry uses an unsupported transport (`.sse`,
/// `.acp`), returns `.{ .unsupported_transport = tag }` without partial results.
/// String slices borrow from `acp_servers`.
pub fn mcpServersFromAcp(
    arena: Allocator,
    acp_servers: []const client_api.McpServer,
) Allocator.Error!McpServerConversionResult {
    for (acp_servers) |srv| {
        switch (srv) {
            .stdio, .http => {},
            .sse, .acp => return .{ .unsupported_transport = std.meta.activeTag(srv) },
        }
    }

    if (acp_servers.len == 0) return .{ .ok = &.{} };

    const configs = try arena.alloc(agent.types.McpServerConfig, acp_servers.len);
    for (acp_servers, 0..) |srv, i| {
        switch (srv) {
            .stdio => |stdio_cfg| {
                const env_vars = try arena.alloc(agent.types.McpEnvVar, stdio_cfg.env.len);
                for (stdio_cfg.env, 0..) |e, j| {
                    env_vars[j] = .{ .name = e.name, .value = e.value };
                }
                configs[i] = .{
                    .stdio = .{
                        .name = stdio_cfg.name,
                        .command = stdio_cfg.command,
                        .args = stdio_cfg.args,
                        .env = env_vars,
                    },
                };
            },
            .http => |http_cfg| {
                const headers = try arena.alloc(agent.types.McpHttpHeader, http_cfg.headers.len);
                for (http_cfg.headers, 0..) |h, j| {
                    headers[j] = .{ .name = h.name, .value = h.value };
                }
                configs[i] = .{
                    .http = .{
                        .name = http_cfg.name,
                        .url = http_cfg.url,
                        .headers = headers,
                    },
                };
            },
            .sse, .acp => unreachable,
        }
    }

    return .{ .ok = configs };
}

/// Extracts the `Delta` payload from a `StreamingChunk` if it is a step delta event.
///
/// - `chunk`: The streaming chunk from the agent layer.
pub fn extractDelta(chunk: agent.types.StreamingChunk) ?llm.types.Delta {
    if (chunk != .model_chunk) return null;
    if (chunk.model_chunk.event != .step_event) return null;
    if (chunk.model_chunk.event.step_event.event != .delta) return null;
    return chunk.model_chunk.event.step_event.event.delta;
}

/// Converts a `ModelOutput` into a `ContentChunk`.
///
/// - `model_output`: The model output payload containing generated text.
pub fn modelOutputToContentChunk(model_output: llm.types.ModelOutput) agent_api.ContentChunk {
    return .{
        .content = .{ .text = model_output.text },
    };
}

/// Converts a `Thought` into a `ContentChunk`.
///
/// - `thought`: The thought payload containing reasoning text.
pub fn thoughtToContentChunk(thought: llm.types.Thought) agent_api.ContentChunk {
    return .{
        .content = .{ .text = thought.text },
    };
}

/// Constructs an `AgentNotification` for an agent message chunk update.
///
/// - `session_id`: The ID of the active session receiving the update.
/// - `model_output`: The model output payload to include in the message chunk notification.
fn agentMessageChunk(session_id: shared_api.SessionId, model_output: llm.types.ModelOutput) agent_api.AgentNotification {
    return .{
        .method = .session_update,
        .params = .{
            .session_update = .{
                .sessionId = session_id,
                .update = .{
                    .agent_message_chunk = modelOutputToContentChunk(model_output),
                },
            },
        },
    };
}

/// Constructs an `AgentNotification` for an agent thought chunk update.
///
/// - `session_id`: The ID of the active session receiving the update.
/// - `thought`: The thought payload to include in the thought chunk notification.
fn agentThoughtChunk(session_id: shared_api.SessionId, thought: llm.types.Thought) agent_api.AgentNotification {
    return .{
        .method = .session_update,
        .params = .{
            .session_update = .{
                .sessionId = session_id,
                .update = .{
                    .agent_thought_chunk = thoughtToContentChunk(thought),
                },
            },
        },
    };
}

/// Constructs an `AgentNotification` for the start of a tool call step.
///
/// Emitted as soon as the model begins a tool call (before any argument deltas arrive),
/// ensuring zero-argument tools still produce an `in_progress` update before `completed`.
fn agentToolCallStart(session_id: shared_api.SessionId, tool_call_start: llm.types.ToolCallStart) agent_api.AgentNotification {
    return .{
        .method = .session_update,
        .params = .{
            .session_update = .{
                .sessionId = session_id,
                .update = .{
                    .tool_call_update = .{
                        .toolCallId = tool_call_start.id,
                        .title = tool_call_start.name,
                        .name = tool_call_start.name,
                        .status = .in_progress,
                        .rawInput = null,
                        .rawOutput = null,
                    },
                },
            },
        },
    };
}

/// Constructs an `AgentNotification` for a tool call update chunk.
///
/// - `arena`: Arena allocator used to JSON-serialize the tool call arguments into `rawInput`.
/// - `session_id`: The ID of the active session receiving the update.
/// - `tool_call_delta`: The tool call delta payload containing tool ID, name, and arguments.
fn agentToolCallUpdate(arena: Allocator, session_id: shared_api.SessionId, tool_call_delta: llm.types.ToolCallDelta) !agent_api.AgentNotification {
    return .{
        .method = .session_update,
        .params = .{
            .session_update = .{
                .sessionId = session_id,
                .update = .{
                    .tool_call_update = .{
                        .toolCallId = tool_call_delta.id,
                        .title = tool_call_delta.name,
                        .name = tool_call_delta.name,
                        .status = .in_progress,
                        .rawInput = try common.json.stringifyAlloc(arena, tool_call_delta.arguments, .{}),
                        .rawOutput = null,
                    },
                },
            },
        },
    };
}

/// Constructs an `AgentNotification` for a tool execution result update.
///
/// - `session_id`: The ID of the active session receiving the update.
/// - `tool_result`: The tool result payload containing tool ID, name, and result string.
fn agentToolResult(session_id: shared_api.SessionId, tool_result: llm.types.ToolResult) agent_api.AgentNotification {
    return .{
        .method = .session_update,
        .params = .{
            .session_update = .{
                .sessionId = session_id,
                .update = .{
                    .tool_call_update = .{
                        .toolCallId = tool_result.id,
                        .title = tool_result.tool_name,
                        .name = tool_result.tool_name,
                        .status = .completed,
                        .rawInput = null,
                        .rawOutput = tool_result.result,
                    },
                },
            },
        },
    };
}

/// Converts a `StreamingChunk` into an optional `AgentNotification`.
///
/// - `arena`: Arena allocator used for temporary fields (such as serialized `rawInput`).
/// - `session_id`: The ID of the active session receiving the update.
/// - `chunk`: The streaming chunk from the agent layer to convert.
pub fn streamingChunkToNotification(arena: Allocator, session_id: shared_api.SessionId, chunk: agent.types.StreamingChunk) !?agent_api.AgentNotification {
    switch (chunk) {
        .model_chunk => |model_chunk| {
            if (model_chunk.event != .step_event) return null;
            return switch (model_chunk.event.step_event.event) {
                .start => |start_payload| switch (start_payload) {
                    .tool_call => |tool_call| agentToolCallStart(session_id, tool_call),
                    .thought, .model_output => null,
                },
                .delta => |delta| switch (delta) {
                    .model_output => |model_output| agentMessageChunk(session_id, model_output),
                    .thought => |thought| agentThoughtChunk(session_id, thought),
                    .tool_call => |tool_call| try agentToolCallUpdate(arena, session_id, tool_call),
                },
                .end => null,
            };
        },
        .tool_result => |tool_result| {
            return agentToolResult(session_id, tool_result);
        },
    }
}

test "extractDelta extracts model output, thought, and tool call deltas" {
    const chunk_output = agent.types.StreamingChunk{
        .model_chunk = .{
            .event = .{
                .step_event = .{
                    .index = 0,
                    .event = .{
                        .delta = .{
                            .model_output = .{ .text = "hello" },
                        },
                    },
                },
            },
        },
    };
    const delta_output = extractDelta(chunk_output);
    try std.testing.expect(delta_output != null);
    try std.testing.expectEqualStrings("hello", delta_output.?.model_output.text);

    const chunk_thought = agent.types.StreamingChunk{
        .model_chunk = .{
            .event = .{
                .step_event = .{
                    .index = 0,
                    .event = .{
                        .delta = .{
                            .thought = .{ .text = "thinking" },
                        },
                    },
                },
            },
        },
    };
    const delta_thought = extractDelta(chunk_thought);
    try std.testing.expect(delta_thought != null);
    try std.testing.expectEqualStrings("thinking", delta_thought.?.thought.text);

    const chunk_tool_call = agent.types.StreamingChunk{
        .model_chunk = .{
            .event = .{
                .step_event = .{
                    .index = 0,
                    .event = .{
                        .delta = .{
                            .tool_call = .{
                                .id = "call-1",
                                .name = "read_file",
                                .arguments = &.{},
                            },
                        },
                    },
                },
            },
        },
    };
    const delta_tool_call = extractDelta(chunk_tool_call);
    try std.testing.expect(delta_tool_call != null);
    try std.testing.expectEqualStrings("call-1", delta_tool_call.?.tool_call.id);
    try std.testing.expectEqualStrings("read_file", delta_tool_call.?.tool_call.name);

    const chunk_other = agent.types.StreamingChunk{
        .model_chunk = .{
            .event = .interaction_created,
        },
    };
    try std.testing.expectEqual(@as(?llm.types.Delta, null), extractDelta(chunk_other));
}

test "modelOutputToContentChunk and thoughtToContentChunk" {
    const content_output = modelOutputToContentChunk(.{ .text = "test output" });
    try std.testing.expectEqualStrings("test output", content_output.content.text);

    const content_thought = thoughtToContentChunk(.{ .text = "test thought" });
    try std.testing.expectEqualStrings("test thought", content_thought.content.text);
}

test "agentMessageChunk and agentThoughtChunk build expected notifications" {
    const session_id: shared_api.SessionId = "session-42";

    const msg_notif = agentMessageChunk(session_id, .{ .text = "message delta" });
    try std.testing.expectEqual(agent_api.AgentNotificationMethod.session_update, msg_notif.method);
    try std.testing.expectEqualStrings(session_id, msg_notif.params.session_update.sessionId);
    try std.testing.expectEqualStrings("message delta", msg_notif.params.session_update.update.agent_message_chunk.content.text);

    const thought_notif = agentThoughtChunk(session_id, .{ .text = "thought delta" });
    try std.testing.expectEqual(agent_api.AgentNotificationMethod.session_update, thought_notif.method);
    try std.testing.expectEqualStrings(session_id, thought_notif.params.session_update.sessionId);
    try std.testing.expectEqualStrings("thought delta", thought_notif.params.session_update.update.agent_thought_chunk.content.text);
}

test "agentToolCallUpdate and agentToolResult build expected notifications" {
    const session_id: shared_api.SessionId = "session-42";
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    const tool_call_notif = try agentToolCallUpdate(arena.allocator(), session_id, .{
        .id = "tc-1",
        .name = "list_dir",
        .arguments = &.{},
    });

    try std.testing.expectEqual(agent_api.AgentNotificationMethod.session_update, tool_call_notif.method);
    try std.testing.expectEqualStrings(session_id, tool_call_notif.params.session_update.sessionId);

    const tc_update = tool_call_notif.params.session_update.update.tool_call_update;
    try std.testing.expectEqualStrings("tc-1", tc_update.toolCallId);
    try std.testing.expectEqualStrings("list_dir", tc_update.name.?);
    try std.testing.expectEqual(agent_api.ToolCallStatus.in_progress, tc_update.status.?);
    try std.testing.expectEqualStrings("[]", tc_update.rawInput.?);
    try std.testing.expect(tc_update.rawOutput == null);

    const tool_result_notif = agentToolResult(session_id, .{
        .id = "tc-1",
        .tool_name = "list_dir",
        .result = "file1.txt\nfile2.txt",
    });
    const tr_update = tool_result_notif.params.session_update.update.tool_call_update;
    try std.testing.expectEqualStrings("tc-1", tr_update.toolCallId);
    try std.testing.expectEqualStrings("list_dir", tr_update.name.?);
    try std.testing.expectEqual(agent_api.ToolCallStatus.completed, tr_update.status.?);
    try std.testing.expect(tr_update.rawInput == null);
    try std.testing.expectEqualStrings("file1.txt\nfile2.txt", tr_update.rawOutput.?);
}

test "streamingChunkToNotification converts streaming chunks correctly" {
    const session_id: shared_api.SessionId = "session-100";

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    // 1. Model output chunk
    const chunk_msg = agent.types.StreamingChunk{
        .model_chunk = .{
            .event = .{
                .step_event = .{
                    .index = 0,
                    .event = .{
                        .delta = .{
                            .model_output = .{ .text = "hello notification" },
                        },
                    },
                },
            },
        },
    };

    const notif_msg = try streamingChunkToNotification(arena.allocator(), session_id, chunk_msg);
    try std.testing.expect(notif_msg != null);
    try std.testing.expectEqualStrings("hello notification", notif_msg.?.params.session_update.update.agent_message_chunk.content.text);

    // 2. Thought chunk
    const chunk_thought = agent.types.StreamingChunk{
        .model_chunk = .{
            .event = .{
                .step_event = .{
                    .index = 0,
                    .event = .{
                        .delta = .{
                            .thought = .{ .text = "deep thought" },
                        },
                    },
                },
            },
        },
    };

    const notif_thought = try streamingChunkToNotification(arena.allocator(), session_id, chunk_thought);
    try std.testing.expect(notif_thought != null);
    try std.testing.expectEqualStrings("deep thought", notif_thought.?.params.session_update.update.agent_thought_chunk.content.text);

    // 3. Tool call chunk
    const chunk_tool_call = agent.types.StreamingChunk{
        .model_chunk = .{
            .event = .{
                .step_event = .{
                    .index = 0,
                    .event = .{
                        .delta = .{
                            .tool_call = .{
                                .id = "tc-99",
                                .name = "grep_search",
                                .arguments = &.{},
                            },
                        },
                    },
                },
            },
        },
    };

    const notif_tc = try streamingChunkToNotification(arena.allocator(), session_id, chunk_tool_call);
    try std.testing.expect(notif_tc != null);
    try std.testing.expectEqualStrings("tc-99", notif_tc.?.params.session_update.update.tool_call_update.toolCallId);
    try std.testing.expectEqual(agent_api.ToolCallStatus.in_progress, notif_tc.?.params.session_update.update.tool_call_update.status.?);

    // 4. Tool result chunk
    const chunk_tool_result = agent.types.StreamingChunk{
        .tool_result = .{
            .id = "tc-99",
            .tool_name = "grep_search",
            .result = "match found",
        },
    };

    const notif_tr = try streamingChunkToNotification(arena.allocator(), session_id, chunk_tool_result);
    try std.testing.expect(notif_tr != null);
    try std.testing.expectEqualStrings("tc-99", notif_tr.?.params.session_update.update.tool_call_update.toolCallId);
    try std.testing.expectEqual(agent_api.ToolCallStatus.completed, notif_tr.?.params.session_update.update.tool_call_update.status.?);
    try std.testing.expectEqualStrings("match found", notif_tr.?.params.session_update.update.tool_call_update.rawOutput.?);

    // 5. Tool call start emits in_progress notification with null rawInput
    const chunk_tool_start = agent.types.StreamingChunk{
        .model_chunk = .{
            .event = .{
                .step_event = .{
                    .index = 1,
                    .event = .{
                        .start = .{
                            .tool_call = .{
                                .id = "tc-zero",
                                .name = "list_channels",
                            },
                        },
                    },
                },
            },
        },
    };
    const notif_tc_start = try streamingChunkToNotification(arena.allocator(), session_id, chunk_tool_start);
    try std.testing.expect(notif_tc_start != null);
    const tc_start_update = notif_tc_start.?.params.session_update.update.tool_call_update;
    try std.testing.expectEqualStrings("tc-zero", tc_start_update.toolCallId);
    try std.testing.expectEqualStrings("list_channels", tc_start_update.name.?);
    try std.testing.expectEqualStrings("list_channels", tc_start_update.title.?);
    try std.testing.expectEqual(agent_api.ToolCallStatus.in_progress, tc_start_update.status.?);
    try std.testing.expect(tc_start_update.rawInput == null);
    try std.testing.expect(tc_start_update.rawOutput == null);

    // 6. Non-tool start, end, and interaction events return null
    const chunk_thought_start = agent.types.StreamingChunk{
        .model_chunk = .{
            .event = .{
                .step_event = .{
                    .index = 0,
                    .event = .{ .start = .thought },
                },
            },
        },
    };
    try std.testing.expectEqual(null, try streamingChunkToNotification(arena.allocator(), session_id, chunk_thought_start));

    const chunk_other = agent.types.StreamingChunk{
        .model_chunk = .{
            .event = .interaction_created,
        },
    };
    try std.testing.expectEqual(null, try streamingChunkToNotification(arena.allocator(), session_id, chunk_other));
}

test mcpServersFromAcp {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    // 1. Empty slice returns empty `.ok`
    {
        const res = try mcpServersFromAcp(alloc, &.{});
        try std.testing.expect(res == .ok);
        try std.testing.expectEqual(@as(usize, 0), res.ok.len);
    }

    // 2. Valid stdio entries convert name, command, args, and env
    {
        const args = [_][]const u8{ "--flag", "value" };
        const env = [_]client_api.EnvVariable{
            .{ .name = "FOO", .value = "bar" },
        };
        const res = try mcpServersFromAcp(alloc, &.{.{
            .stdio = .{
                .name = "srv1",
                .command = "mock-mcp-server",
                .args = &args,
                .env = &env,
            },
        }});
        try std.testing.expect(res == .ok);
        try std.testing.expectEqual(@as(usize, 1), res.ok.len);
        const s = res.ok[0].stdio;
        try std.testing.expectEqualStrings("srv1", s.name);
        try std.testing.expectEqualStrings("mock-mcp-server", s.command);
        try std.testing.expectEqual(@as(usize, 2), s.args.len);
        try std.testing.expectEqualStrings("--flag", s.args[0]);
        try std.testing.expectEqual(@as(usize, 1), s.env.len);
        try std.testing.expectEqualStrings("FOO", s.env[0].name);
        try std.testing.expectEqualStrings("bar", s.env[0].value);
        try std.testing.expectEqual(@as(?[]const u8, null), s.cwd);
    }

    // 3. Valid http entries convert name, url, and headers (including mixed stdio + http)
    {
        const hdrs = [_]client_api.HttpHeader{
            .{ .name = "Authorization", .value = "Bearer xyz" },
        };
        const res = try mcpServersFromAcp(alloc, &.{
            .{ .stdio = .{ .name = "s1", .command = "mock-mcp-server" } },
            .{ .http = .{
                .name = "mm",
                .url = "http://127.0.0.1:8000/mcp",
                .headers = &hdrs,
            } },
        });
        try std.testing.expect(res == .ok);
        try std.testing.expectEqual(@as(usize, 2), res.ok.len);
        try std.testing.expect(res.ok[0] == .stdio);
        try std.testing.expect(res.ok[1] == .http);
        const h = res.ok[1].http;
        try std.testing.expectEqualStrings("mm", h.name);
        try std.testing.expectEqualStrings("http://127.0.0.1:8000/mcp", h.url);
        try std.testing.expectEqual(@as(usize, 1), h.headers.len);
        try std.testing.expectEqualStrings("Authorization", h.headers[0].name);
        try std.testing.expectEqualStrings("Bearer xyz", h.headers[0].value);
    }

    // 4. Unsupported transports fail fast before returning partial results
    {
        const res = try mcpServersFromAcp(alloc, &.{
            .{ .stdio = .{ .name = "ok", .command = "mock-mcp-server" } },
            .{ .sse = {} },
        });
        try std.testing.expect(res == .unsupported_transport);
        try std.testing.expectEqual(client_api.McpServerType.sse, res.unsupported_transport);
    }
    {
        const res = try mcpServersFromAcp(alloc, &.{.{ .acp = {} }});
        try std.testing.expectEqual(client_api.McpServerType.acp, res.unsupported_transport);
    }
}

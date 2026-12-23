//! Connects to configured MCP servers, adapts their tools to `agent.Tool`,
//! and manages tool naming, collision detection, and execution formatting.

const std = @import("std");
const builtin = @import("builtin");
const agent = @import("agent");
const common = @import("common");
const llm = @import("llm");
const testing = @import("testing");
const Client = @import("Client.zig");
const protocol = @import("protocol.zig");
const schema = @import("schema.zig");
const StdioTransport = @import("StdioTransport.zig");
const Transport = @import("Transport.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;

const ToolSet = @This();

pub const NamingPolicy = enum {
    prefix_server,
    raw,
    prefix_on_collision,
};

pub const ServerSpec = struct {
    name: []const u8,
    command: []const u8,
    args: []const []const u8 = &.{},
    env: []const StdioTransport.EnvVar = &.{},
    cwd: ?[]const u8 = null,
    base_environ_map: ?*const std.process.Environ.Map = null,
    stderr: std.process.SpawnOptions.StdIo = .inherit,
};

pub const Options = struct {
    naming_policy: NamingPolicy = .prefix_server,
    client_options: Client.Options = .{},
    reserved_names: []const []const u8 = &.{},
    /// Optional out-pointer populated with the failing server's `spec.name` (borrowing from `servers`)
    /// if initialization fails while connecting/initializing/listing that server.
    failed_server_name: ?*?[]const u8 = null,
};

pub const InitError = error{
    DuplicateToolName,
} || StdioTransport.InitError || Client.Error || Io.ConcurrentError;

pub const McpTool = struct {
    tool: agent.Tool,
    client: *Client,
    raw_name: []const u8,

    const vtable: agent.Tool.VTable = .{
        .execute = executeImpl,
        .deinit = null,
    };

    fn executeImpl(
        tool: *const agent.Tool,
        allocator: Allocator,
        _: Io,
        _: agent.ToolCallContext,
        args: []const llm.types.Argument,
    ) agent.Tool.CallError![]const u8 {
        const self: *const McpTool = @fieldParentPtr("tool", tool);

        var temp_arena = std.heap.ArenaAllocator.init(allocator);
        defer temp_arena.deinit();

        const json_args = try schema.argumentsToJsonValue(temp_arena.allocator(), args);

        var call_res = self.client.callTool(allocator, self.raw_name, json_args) catch |err| switch (err) {
            error.OutOfMemory, error.Canceled => |e| return e,
            error.Timeout => {
                return try std.fmt.allocPrint(
                    allocator,
                    "Error calling MCP tool '{s}': request timed out",
                    .{self.raw_name},
                );
            },
            error.TransportClosed => {
                return try std.fmt.allocPrint(
                    allocator,
                    "Error calling MCP tool '{s}': MCP transport closed",
                    .{self.raw_name},
                );
            },
            else => {
                return try std.fmt.allocPrint(
                    allocator,
                    "Error calling MCP tool '{s}': {s}",
                    .{ self.raw_name, @errorName(err) },
                );
            },
        };
        defer call_res.deinit();

        switch (call_res) {
            .rpc_error => |rpc_err| {
                return try std.fmt.allocPrint(
                    allocator,
                    "MCP JSON-RPC error ({d}) calling '{s}': {s}",
                    .{ rpc_err.err.code, self.raw_name, rpc_err.err.message },
                );
            },
            .ok => |ok_res| {
                return try formatCallToolResult(allocator, ok_res.value);
            },
        }
    }
};

allocator: Allocator,
io: Io,
arena: std.heap.ArenaAllocator,
transports: []*Transport,
clients: []*Client,
tool_ptrs: []const *const agent.Tool,

const ConnectedServer = struct {
    name: []const u8,
    client: *Client,
    listed: ?Client.ListedTools,

    fn toolDefs(self: *const ConnectedServer) []const protocol.McpToolDef {
        return if (self.listed) |l| l.tools else &.{};
    }
};

/// Spawns MCP servers, initializes connections, lists tools, converts schemas,
/// and exposes all tools as `*const agent.Tool` entries.
pub fn init(allocator: Allocator, io: Io, servers: []const ServerSpec, options: Options) InitError!ToolSet {
    if (options.failed_server_name) |out| out.* = null;

    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();

    var transports: std.ArrayList(*Transport) = .empty;
    var clients: std.ArrayList(*Client) = .empty;
    var connected: std.ArrayList(ConnectedServer) = .empty;

    defer {
        for (connected.items) |*srv| {
            if (srv.listed) |*l| l.deinit();
        }
        connected.deinit(allocator);
    }

    errdefer {
        for (clients.items) |c| {
            c.deinit();
        }
        clients.deinit(allocator);

        for (transports.items) |t| {
            t.deinit(io);
        }
        transports.deinit(allocator);
    }

    for (servers) |spec| {
        if (options.failed_server_name) |out| out.* = spec.name;

        const stdio = try StdioTransport.init(allocator, io, .{
            .command = spec.command,
            .args = spec.args,
            .env = spec.env,
            .cwd = spec.cwd,
            .base_environ_map = spec.base_environ_map,
            .stderr = spec.stderr,
        });
        const transport = stdio.asTransport();
        transports.append(allocator, transport) catch |err| {
            transport.deinit(io);
            return err;
        };

        const client = try Client.init(allocator, io, transport, options.client_options);
        clients.append(allocator, client) catch |err| {
            client.deinit();
            return err;
        };

        var init_res = try client.initialize();
        const advertises_tools = switch (init_res.value.capabilities) {
            .object => |obj| if (obj.get("tools")) |t| t == .object else false,
            else => false,
        };
        init_res.deinit();

        var maybe_listed: ?Client.ListedTools = if (advertises_tools)
            try client.listTools(allocator)
        else
            null;
        errdefer if (maybe_listed) |*l| l.deinit();

        try connected.append(allocator, .{
            .name = spec.name,
            .client = client,
            .listed = maybe_listed,
        });
    }
    if (options.failed_server_name) |out| out.* = null;

    // Count sanitized raw names when using `.prefix_on_collision` so collisions
    // across servers or against `options.reserved_names` are detected before resolving.
    var raw_counts: std.StringHashMapUnmanaged(usize) = .empty;
    defer raw_counts.deinit(allocator);

    if (options.naming_policy == .prefix_on_collision) {
        for (options.reserved_names) |res_name| {
            const gop = try raw_counts.getOrPut(allocator, res_name);
            if (!gop.found_existing) gop.value_ptr.* = 0;
            gop.value_ptr.* += 1;
        }
        for (connected.items) |srv| {
            for (srv.toolDefs()) |tool_def| {
                const sanitized_raw = try sanitizeToolName(arena.allocator(), tool_def.name);
                const gop = try raw_counts.getOrPut(allocator, sanitized_raw);
                if (!gop.found_existing) gop.value_ptr.* = 0;
                gop.value_ptr.* += 1;
            }
        }
    }

    var seen_names: std.StringHashMapUnmanaged(void) = .empty;
    defer seen_names.deinit(allocator);

    for (options.reserved_names) |res_name| {
        try seen_names.put(allocator, res_name, {});
    }

    var tool_ptrs: std.ArrayList(*const agent.Tool) = .empty;
    defer tool_ptrs.deinit(allocator);

    const arena_alloc = arena.allocator();

    for (connected.items) |srv| {
        for (srv.toolDefs()) |tool_def| {
            const resolved_name = switch (options.naming_policy) {
                .prefix_server => try makePrefixedName(arena_alloc, srv.name, tool_def.name),
                .raw => try sanitizeToolName(arena_alloc, tool_def.name),
                .prefix_on_collision => blk: {
                    const sanitized_raw = try sanitizeToolName(arena_alloc, tool_def.name);
                    const count = raw_counts.get(sanitized_raw) orelse 0;
                    if (count > 1) {
                        break :blk try makePrefixedName(arena_alloc, srv.name, tool_def.name);
                    }
                    break :blk sanitized_raw;
                },
            };

            const gop = try seen_names.getOrPut(allocator, resolved_name);
            if (gop.found_existing) {
                return error.DuplicateToolName;
            }

            const descriptor = try schema.convertInputSchema(
                arena_alloc,
                resolved_name,
                tool_def.description orelse "",
                tool_def.inputSchema,
            );
            const raw_name_copy = try arena_alloc.dupe(u8, tool_def.name);

            const mcp_tool = try arena_alloc.create(McpTool);
            mcp_tool.* = .{
                .tool = .{
                    .descriptor = descriptor,
                    .vtable = &McpTool.vtable,
                },
                .client = srv.client,
                .raw_name = raw_name_copy,
            };
            try tool_ptrs.append(allocator, &mcp_tool.tool);
        }
    }

    const owned_tool_ptrs = try arena_alloc.dupe(*const agent.Tool, tool_ptrs.items);
    const owned_clients = try allocator.dupe(*Client, clients.items);
    errdefer allocator.free(owned_clients);
    const owned_transports = try allocator.dupe(*Transport, transports.items);

    clients.deinit(allocator);
    transports.deinit(allocator);

    return .{
        .allocator = allocator,
        .io = io,
        .arena = arena,
        .transports = owned_transports,
        .clients = owned_clients,
        .tool_ptrs = owned_tool_ptrs,
    };
}

/// Returns the borrowed slice of `*const agent.Tool` exposed by this `ToolSet`.
pub fn tools(self: *const ToolSet) []const *const agent.Tool {
    return self.tool_ptrs;
}

/// Tears down all MCP clients, transports, and the tool/schema arena.
pub fn deinit(self: *ToolSet) void {
    for (self.clients) |c| {
        c.deinit();
    }
    self.allocator.free(self.clients);

    for (self.transports) |t| {
        t.deinit(self.io);
    }
    self.allocator.free(self.transports);

    self.arena.deinit();
    self.* = undefined;
}

fn makePrefixedName(arena: Allocator, server_name: []const u8, tool_name: []const u8) Allocator.Error![]const u8 {
    const combined = try std.fmt.allocPrint(arena, "{s}_{s}", .{ server_name, tool_name });
    return try sanitizeToolName(arena, combined);
}

fn sanitizeToolName(arena: Allocator, raw: []const u8) Allocator.Error![]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    try buf.ensureTotalCapacity(arena, @min(raw.len + 4, 64));

    if (raw.len == 0) {
        return try arena.dupe(u8, "tool");
    }

    const first_valid = isAllowedChar(raw[0]);
    const first_char = if (first_valid) raw[0] else '_';
    if (!std.ascii.isAlphabetic(first_char) and first_char != '_') {
        try buf.appendSlice(arena, "mcp_");
    }

    for (raw) |c| {
        if (buf.items.len >= 64) break;
        const mapped: u8 = if (isAllowedChar(c)) c else '_';
        try buf.append(arena, mapped);
    }

    if (buf.items.len > 64) {
        buf.items.len = 64;
    }

    return try buf.toOwnedSlice(arena);
}

fn isAllowedChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c == '-';
}

fn formatCallToolResult(allocator: Allocator, result: protocol.CallToolResult) Allocator.Error![]const u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();

    var has_content = false;
    for (result.content) |block| {
        if (has_content) {
            out.writer.writeByte('\n') catch return error.OutOfMemory;
        }
        formatContentBlock(&out.writer, block) catch return error.OutOfMemory;
        has_content = true;
    }

    if (out.written().len == 0) {
        if (result.structuredContent) |sc| {
            var stringifier: std.json.Stringify = .{
                .writer = &out.writer,
                .options = .{},
            };
            stringifier.write(sc) catch return error.OutOfMemory;
        }
    }

    const body = out.written();
    if (result.isError orelse false) {
        if (body.len == 0) {
            return try allocator.dupe(u8, "MCP tool error: Unknown error");
        }
        return try std.fmt.allocPrint(allocator, "MCP tool error: {s}", .{body});
    }

    return try out.toOwnedSlice();
}

fn formatContentBlock(writer: *std.Io.Writer, block: protocol.ContentBlock) !void {
    switch (block) {
        .text => |t| try writer.writeAll(t.text),
        .image => |img| try writer.print("[image: {s}, {d} bytes base64]", .{ img.mimeType, img.data.len }),
        .audio => |aud| try writer.print("[audio: {s}, {d} bytes base64]", .{ aud.mimeType, aud.data.len }),
        .resource => |r| {
            if (r.resource.text) |txt| {
                try writer.print("[resource {s}]:\n{s}", .{ r.resource.uri, txt });
            } else if (r.resource.blob) |blob| {
                const mime = r.resource.mimeType orelse "application/octet-stream";
                try writer.print("[resource {s}: {s}, {d} bytes base64]", .{ r.resource.uri, mime, blob.len });
            } else {
                try writer.print("[resource {s}]", .{r.resource.uri});
            }
        },
        .resource_link => |rl| {
            try writer.print("[resource_link: {s}", .{rl.uri});
            if (rl.title orelse rl.name) |label| {
                try writer.print(" ({s})", .{label});
            }
            if (rl.mimeType) |mime| {
                try writer.print(" [{s}]", .{mime});
            }
            if (rl.description) |desc| {
                try writer.print(" - {s}", .{desc});
            }
            try writer.writeByte(']');
        },
        .unknown => |val| {
            var stringifier: std.json.Stringify = .{
                .writer = writer,
                .options = .{},
            };
            try stringifier.write(val);
        },
    }
}

// --- Tests ---

const mock_mcp_script =
    \\while IFS= read -r line; do
    \\  case "$line" in
    \\    *'"method":"initialize"'*)
    \\      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
    \\      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"sh-mock","version":"1.0"}}}\n' "$id"
    \\      ;;
    \\    *'"method":"notifications/initialized"'*)
    \\      ;;
    \\    *'"method":"tools/list"'*)
    \\      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
    \\      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"echo.v1","description":"Echo tool","inputSchema":{"type":"object","properties":{"msg":{"type":"string"}},"required":["msg"]}},{"name":"fail_tool","description":"Fails","inputSchema":{"type":"object"}},{"name":"rpc_err_tool","description":"RPC error","inputSchema":{"type":"object"}}]}}\n' "$id"
    \\      ;;
    \\    *'"method":"tools/call"'*)
    \\      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
    \\      case "$line" in
    \\        *'"name":"echo.v1"'*)
    \\          cwd_now=$(pwd -P)
    \\          printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"env=%s cwd=%s"}]}}\n' "$id" "${MOCK_ENV:-unset}" "$cwd_now"
    \\          ;;
    \\        *'"name":"fail_tool"'*)
    \\          printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"bad input"}],"isError":true}}\n' "$id"
    \\          ;;
    \\        *'"name":"rpc_err_tool"'*)
    \\          printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32602,"message":"Invalid params from server"}}\n' "$id"
    \\          ;;
    \\      esac
    \\      ;;
    \\  esac
    \\done
;

test "ToolSet subprocess integration: env, cwd, naming policy, sanitization, execution, and error formatting" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, allocator);
    defer allocator.free(tmp_path);

    var tool_set = try ToolSet.init(allocator, io, &.{.{
        .name = "my.srv",
        .command = "sh",
        .args = &.{ "-c", mock_mcp_script },
        .env = &.{.{ .name = "MOCK_ENV", .value = "hello_mcp" }},
        .cwd = tmp_path,
        .stderr = .ignore,
    }}, .{
        .naming_policy = .prefix_server,
    });
    defer tool_set.deinit();

    const ts_tools = tool_set.tools();
    try std.testing.expectEqual(@as(usize, 3), ts_tools.len);
    try std.testing.expectEqualStrings("my_srv_echo_v1", ts_tools[0].descriptor.name);
    try std.testing.expectEqualStrings("my_srv_fail_tool", ts_tools[1].descriptor.name);
    try std.testing.expectEqualStrings("my_srv_rpc_err_tool", ts_tools[2].descriptor.name);

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();

    var session = try agent.Session.init(allocator, io, mock_provider.provider(), .{
        .model = .{ .id = "mock-model", .display_name = "Mock Model" },
        .tools = ts_tools,
    });
    defer session.deinit();

    const echo_args = [_]llm.types.Argument{
        .{ .name = "msg", .value = .{ .string = "hi" } },
    };
    const tool_calls = [_]llm.types.ToolCall{
        .{ .id = "call_1", .name = "my_srv_echo_v1", .arguments = &echo_args },
        .{ .id = "call_2", .name = "my_srv_fail_tool", .arguments = &.{} },
        .{ .id = "call_3", .name = "my_srv_rpc_err_tool", .arguments = &.{} },
    };

    var step1 = testing.MockProvider.stepResult(&.{}, &.{}, &tool_calls);
    var step2 = testing.MockProvider.stepResult(&.{.{ .text = "done" }}, &.{}, &.{});
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = &step1, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = &step2, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    var turn_res = try session.executeTurn(.{ .prompt = "run mcp tools" });
    defer turn_res.deinit();

    const expected_echo = try std.fmt.allocPrint(allocator, "env=hello_mcp cwd={s}", .{tmp_path});
    defer allocator.free(expected_echo);

    var found_echo = false;
    var found_fail = false;
    var found_rpc_err = false;
    for (turn_res.intermediate_steps) |step| {
        if (step != .tool_result) continue;
        const tr = step.tool_result.value;
        if (std.mem.eql(u8, tr.id, "call_1")) {
            found_echo = true;
            try std.testing.expectEqualStrings(expected_echo, tr.result);
        } else if (std.mem.eql(u8, tr.id, "call_2")) {
            found_fail = true;
            try std.testing.expectEqualStrings("MCP tool error: bad input", tr.result);
        } else if (std.mem.eql(u8, tr.id, "call_3")) {
            found_rpc_err = true;
            try std.testing.expectEqualStrings(
                "MCP JSON-RPC error (-32602) calling 'rpc_err_tool': Invalid params from server",
                tr.result,
            );
        }
    }
    try std.testing.expect(found_echo);
    try std.testing.expect(found_fail);
    try std.testing.expect(found_rpc_err);
}

test "ToolSet naming policies (.raw, .prefix_on_collision) and DuplicateToolName rejection" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const single_tool_script =
        \\while IFS= read -r line; do
        \\  case "$line" in
        \\    *'"method":"initialize"'*)
        \\      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
        \\      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-06-18","capabilities":{"tools":{}}}}\n' "$id"
        \\      ;;
        \\    *'"method":"tools/list"'*)
        \\      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
        \\      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"shared","inputSchema":{"type":"object"}},{"name":"unique","inputSchema":{"type":"object"}}]}}\n' "$id"
        \\      ;;
        \\  esac
        \\done
    ;
    const second_tool_script =
        \\while IFS= read -r line; do
        \\  case "$line" in
        \\    *'"method":"initialize"'*)
        \\      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
        \\      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-06-18","capabilities":{"tools":{}}}}\n' "$id"
        \\      ;;
        \\    *'"method":"tools/list"'*)
        \\      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
        \\      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"shared","inputSchema":{"type":"object"}},{"name":"shell","inputSchema":{"type":"object"}}]}}\n' "$id"
        \\      ;;
        \\  esac
        \\done
    ;

    // 1. `.prefix_on_collision` prefixes both sibling collisions (`shared`) and `reserved_names` collisions (`shell`)
    {
        var ts = try ToolSet.init(allocator, io, &.{
            .{ .name = "s1", .command = "sh", .args = &.{ "-c", single_tool_script }, .stderr = .ignore },
            .{ .name = "s2", .command = "sh", .args = &.{ "-c", second_tool_script }, .stderr = .ignore },
        }, .{
            .naming_policy = .prefix_on_collision,
            .reserved_names = &.{"shell"},
        });
        defer ts.deinit();

        const list = ts.tools();
        try std.testing.expectEqual(@as(usize, 4), list.len);
        try std.testing.expectEqualStrings("s1_shared", list[0].descriptor.name);
        try std.testing.expectEqualStrings("unique", list[1].descriptor.name);
        try std.testing.expectEqualStrings("s2_shared", list[2].descriptor.name);
        try std.testing.expectEqualStrings("s2_shell", list[3].descriptor.name);
    }

    // 2. `.raw` rejects duplicate names across servers
    try std.testing.expectError(error.DuplicateToolName, ToolSet.init(allocator, io, &.{
        .{ .name = "s1", .command = "sh", .args = &.{ "-c", single_tool_script }, .stderr = .ignore },
        .{ .name = "s2", .command = "sh", .args = &.{ "-c", second_tool_script }, .stderr = .ignore },
    }, .{
        .naming_policy = .raw,
    }));

    // 3. `.raw` rejects collision against `reserved_names`
    try std.testing.expectError(error.DuplicateToolName, ToolSet.init(allocator, io, &.{
        .{ .name = "s2", .command = "sh", .args = &.{ "-c", second_tool_script }, .stderr = .ignore },
    }, .{
        .naming_policy = .raw,
        .reserved_names = &.{"shell"},
    }));
}

test "ToolSet fail-fast cleanup on second server failure and value-move pointer stability" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. First server succeeds, second server fails spawn -> first server cleaned up with zero leaks.
    try std.testing.expectError(error.FileNotFound, ToolSet.init(allocator, io, &.{
        .{ .name = "ok", .command = "sh", .args = &.{ "-c", mock_mcp_script }, .stderr = .ignore },
        .{ .name = "bad", .command = "/nonexistent/mcp/binary", .stderr = .ignore },
    }, .{}));

    // 2. Moving ToolSet by value preserves *McpTool and *Client pointer stability.
    var original = try ToolSet.init(allocator, io, &.{.{
        .name = "srv",
        .command = "sh",
        .args = &.{ "-c", mock_mcp_script },
        .stderr = .ignore,
    }}, .{});
    var moved = original;
    original = undefined;
    defer moved.deinit();

    var mock_provider = testing.MockProvider{};
    defer mock_provider.deinit();
    var session = try agent.Session.init(allocator, io, mock_provider.provider(), .{
        .model = .{ .id = "m", .display_name = "M" },
        .tools = moved.tools(),
    });
    defer session.deinit();

    const args = [_]llm.types.Argument{.{ .name = "msg", .value = .{ .string = "x" } }};
    const calls = [_]llm.types.ToolCall{.{ .id = "c1", .name = "srv_echo_v1", .arguments = &args }};
    var s1 = testing.MockProvider.stepResult(&.{}, &.{}, &calls);
    var s2 = testing.MockProvider.stepResult(&.{.{ .text = "ok" }}, &.{}, &.{});
    const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
        .{ .result = &s1, .continuation = testing.MockProvider.stepContinuation() },
        .{ .result = &s2, .continuation = testing.MockProvider.stepContinuation() },
    };
    mock_provider.execute_step_results = &outcomes;

    var res = try session.executeTurn(.{ .prompt = "go" });
    defer res.deinit();
    try std.testing.expectEqualStrings("ok", res.final_step.model_output[0].text);
}

test "sanitizeToolName handles invalid start chars, special chars, and 64-char limit" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    try std.testing.expectEqualStrings("tool", try sanitizeToolName(alloc, ""));
    try std.testing.expectEqualStrings("mcp_9tool", try sanitizeToolName(alloc, "9tool"));
    try std.testing.expectEqualStrings("mcp_-flag", try sanitizeToolName(alloc, "-flag"));
    try std.testing.expectEqualStrings("ns_get_item_v2", try sanitizeToolName(alloc, "ns.get/item:v2"));

    const long_name: [80]u8 = @splat('a');
    const sanitized = try sanitizeToolName(alloc, &long_name);
    try std.testing.expectEqual(@as(usize, 64), sanitized.len);
}

test "formatCallToolResult handles all ContentBlock variants, structuredContent fallback, and empty isError" {
    const allocator = std.testing.allocator;

    // Mixed content blocks
    {
        const blocks = &[_]protocol.ContentBlock{
            .{ .text = .{ .text = "line1" } },
            .{ .image = .{ .data = "AAEC", .mimeType = "image/png" } },
            .{ .audio = .{ .data = "AQID", .mimeType = "audio/mp3" } },
            .{ .resource = .{ .resource = .{ .uri = "file:///x", .text = "doc" } } },
            .{ .resource_link = .{ .uri = "file:///y", .name = "y.txt", .mimeType = "text/plain" } },
        };
        const formatted = try formatCallToolResult(allocator, .{ .content = blocks });
        defer allocator.free(formatted);
        try std.testing.expectEqualStrings(
            "line1\n[image: image/png, 4 bytes base64]\n[audio: audio/mp3, 4 bytes base64]\n[resource file:///x]:\ndoc\n[resource_link: file:///y (y.txt) [text/plain]]",
            formatted,
        );
    }

    // structuredContent fallback
    {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, "{\"ok\":true}", .{});
        defer parsed.deinit();
        const formatted = try formatCallToolResult(allocator, .{
            .content = &.{},
            .structuredContent = parsed.value,
        });
        defer allocator.free(formatted);
        try std.testing.expectEqualStrings("{\"ok\":true}", formatted);
    }

    // empty isError: true -> Unknown error
    {
        const formatted = try formatCallToolResult(allocator, .{
            .content = &.{},
            .isError = true,
        });
        defer allocator.free(formatted);
        try std.testing.expectEqualStrings("MCP tool error: Unknown error", formatted);
    }
}

test "ToolSet.init skips tools/list when server does not advertise capabilities.tools and reports failed_server_name" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. Server advertising only resources (would fail with -32601 if tools/list were called)
    {
        const script =
            \\while IFS= read -r line; do
            \\  case "$line" in
            \\    *'"method":"initialize"'*)
            \\      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
            \\      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-06-18","capabilities":{"resources":{}}}}\n' "$id"
            \\      ;;
            \\    *'"method":"tools/list"'*)
            \\      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
            \\      printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32601,"message":"Method not found"}}\n' "$id"
            \\      ;;
            \\  esac
            \\done
        ;
        var failed_name: ?[]const u8 = null;
        var ts = try ToolSet.init(allocator, io, &.{.{
            .name = "resources_only",
            .command = "sh",
            .args = &.{ "-c", script },
            .stderr = .ignore,
        }}, .{ .failed_server_name = &failed_name });
        defer ts.deinit();

        try std.testing.expectEqual(@as(?[]const u8, null), failed_name);
        try std.testing.expectEqual(@as(usize, 0), ts.tools().len);
    }

    // 2. Failing server populates failed_server_name
    {
        var failed_name: ?[]const u8 = null;
        const res = ToolSet.init(allocator, io, &.{.{
            .name = "broken_srv",
            .command = "sh",
            .args = &.{ "-c", "exit 1" },
            .stderr = .ignore,
        }}, .{ .failed_server_name = &failed_name });
        try std.testing.expectError(error.TransportClosed, res);
        try std.testing.expectEqualStrings("broken_srv", failed_name.?);
    }
}

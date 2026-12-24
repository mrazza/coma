//! Multiplexed MCP client over a message-oriented `Transport`.

const std = @import("std");
const build_options = @import("build_options");
const common = @import("common");
const protocol = @import("protocol.zig");
const Transport = @import("Transport.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const json_rpc = common.json_rpc;

const Client = @This();

pub const Options = struct {
    client_info: protocol.Implementation = .{
        .name = "coma",
        .version = build_options.version,
    },
    init_timeout_ms: ?u64 = 30_000,
    list_timeout_ms: ?u64 = 30_000,
    call_timeout_ms: ?u64 = 60_000,
    /// Maximum number of `tools/list` pages to follow before rejecting with `error.InvalidResponse`.
    max_list_tools_pages: usize = 100,
};

pub const Error = error{
    UnsupportedProtocolVersion,
    InvalidResponse,
    RpcError,
} || Transport.Error || Io.Timeout.Error;

/// Passive outcome of calling an MCP tool, allocated into the caller's `arena`.
pub const CallOutcome = union(enum) {
    ok: protocol.CallToolResult,
    rpc_error: json_rpc.Error,
};

const ResponseOutcome = union(enum) {
    result: struct {
        arena: std.heap.ArenaAllocator,
        value: std.json.Value,
    },
    rpc_error: struct {
        arena: std.heap.ArenaAllocator,
        err: json_rpc.Error,
    },
    transport_error: Transport.Error,

    fn deinit(self: *ResponseOutcome) void {
        switch (self.*) {
            .result => |*r| r.arena.deinit(),
            .rpc_error => |*e| e.arena.deinit(),
            .transport_error => {},
        }
    }
};

const PendingRequest = struct {
    event: Io.Event = .unset,
    outcome: ?ResponseOutcome = null,

    fn deinitOutcome(self: *PendingRequest) void {
        if (self.outcome) |*o| {
            o.deinit();
            self.outcome = null;
        }
    }
};

allocator: Allocator,
io: Io,
transport: *Transport,
options: Options,
next_id: std.atomic.Value(u64),
mutex: Io.Mutex,
send_mutex: Io.Mutex,
closed: bool,
terminal_error: Transport.Error,
pending: std.AutoHashMapUnmanaged(u64, *PendingRequest),
reader_group: Io.Group,

/// Creates a heap-allocated `Client` and starts its background reader task.
/// `allocator` must be thread-safe. `transport` is borrowed and must outlive `Client`.
pub fn init(allocator: Allocator, io: Io, transport: *Transport, options: Options) (Allocator.Error || Io.ConcurrentError)!*Client {
    const self = try allocator.create(Client);
    errdefer allocator.destroy(self);

    self.* = .{
        .allocator = allocator,
        .io = io,
        .transport = transport,
        .options = options,
        .next_id = .init(1),
        .mutex = .init,
        .send_mutex = .init,
        .closed = false,
        .terminal_error = error.TransportClosed,
        .pending = .empty,
        .reader_group = .init,
    };

    try self.reader_group.concurrent(io, readerLoop, .{self});
    return self;
}

/// Closes the transport, waits for the reader task to exit, and frees client memory.
pub fn deinit(self: *Client) void {
    self.transport.close(self.io);
    self.reader_group.cancel(self.io);

    self.mutex.lockUncancelable(self.io);
    var it = self.pending.valueIterator();
    while (it.next()) |req_ptr| {
        req_ptr.*.deinitOutcome();
    }
    self.pending.deinit(self.allocator);
    self.mutex.unlock(self.io);

    self.allocator.destroy(self);
}

/// Performs the MCP `initialize` handshake and sends `notifications/initialized`.
///
/// All retained strings and JSON values in the returned `InitializeResult` are allocated
/// into the caller-provided `arena`.
pub fn initialize(self: *Client, arena: Allocator) Error!protocol.InitializeResult {
    const outcome = try self.sendRequest(
        "initialize",
        protocol.InitializeParams{
            .protocolVersion = protocol.latest_protocol_version,
            .capabilities = .{},
            .clientInfo = self.options.client_info,
        },
        self.options.init_timeout_ms,
    );

    switch (outcome) {
        .transport_error => |e| return e,
        .rpc_error => |*e| {
            e.arena.deinit();
            return error.RpcError;
        },
        .result => |res| {
            var res_arena = res.arena;
            defer res_arena.deinit();

            var init_val = std.json.innerParseFromValue(
                protocol.InitializeResult,
                arena,
                res.value,
                .{ .ignore_unknown_fields = true, .allocate = .alloc_always },
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.InvalidResponse,
            };

            if (!protocol.isSupportedProtocolVersion(init_val.protocolVersion)) {
                return error.UnsupportedProtocolVersion;
            }

            init_val.capabilities = protocol.cloneJsonValue(arena, init_val.capabilities) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.NestingTooDeep => return error.InvalidResponse,
            };

            try self.transport.setProtocolVersion(self.io, init_val.protocolVersion);
            try self.sendNotification("notifications/initialized", @as(?struct {}, null));

            return init_val;
        },
    }
}

/// Lists all tools exposed by the MCP server, following `nextCursor` pagination.
///
/// All returned `McpToolDef` entries, strings, and `inputSchema` trees are allocated
/// into the caller-provided `arena`.
pub fn listTools(self: *Client, arena: Allocator) Error![]const protocol.McpToolDef {
    var all_tools: std.ArrayList(protocol.McpToolDef) = .empty;
    defer all_tools.deinit(self.allocator);
    var seen_cursors: std.StringHashMapUnmanaged(void) = .empty;
    defer seen_cursors.deinit(self.allocator);
    var cursor: ?[]const u8 = null;
    var page_count: usize = 0;

    while (true) {
        if (page_count >= self.options.max_list_tools_pages) {
            return error.InvalidResponse;
        }
        page_count += 1;

        const outcome = try self.sendRequest(
            "tools/list",
            protocol.ListToolsParams{ .cursor = cursor },
            self.options.list_timeout_ms,
        );

        switch (outcome) {
            .transport_error => |e| return e,
            .rpc_error => |*e| {
                e.arena.deinit();
                return error.RpcError;
            },
            .result => |res| {
                var res_arena = res.arena;
                defer res_arena.deinit();

                const page_res = std.json.innerParseFromValue(
                    protocol.ListToolsResult,
                    arena,
                    res.value,
                    .{ .ignore_unknown_fields = true, .allocate = .alloc_always },
                ) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.InvalidResponse,
                };

                try all_tools.ensureUnusedCapacity(self.allocator, page_res.tools.len);
                for (page_res.tools) |tool_def| {
                    var cloned = tool_def;
                    cloned.inputSchema = protocol.cloneJsonValue(arena, tool_def.inputSchema) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        error.NestingTooDeep => return error.InvalidResponse,
                    };
                    all_tools.appendAssumeCapacity(cloned);
                }

                if (page_res.nextCursor) |next| {
                    if (next.len == 0) break;
                    const gop = try seen_cursors.getOrPut(self.allocator, next);
                    if (gop.found_existing) return error.InvalidResponse;
                    cursor = next;
                } else {
                    break;
                }
            },
        }
    }

    return try arena.dupe(protocol.McpToolDef, all_tools.items);
}

/// Calls an MCP tool by name with JSON arguments and returns the passive `CallOutcome`
/// allocated into the caller-provided `arena`.
pub fn callTool(
    self: *Client,
    arena: Allocator,
    name: []const u8,
    arguments: std.json.Value,
) Error!CallOutcome {
    const args_opt: ?std.json.Value = if (arguments == .null) null else arguments;
    const outcome = try self.sendRequest(
        "tools/call",
        protocol.CallToolParams{
            .name = name,
            .arguments = args_opt,
        },
        self.options.call_timeout_ms,
    );

    switch (outcome) {
        .transport_error => |e| return e,
        .rpc_error => |e| {
            var err_arena = e.arena;
            defer err_arena.deinit();

            const cloned_msg = try arena.dupe(u8, e.err.message);
            const cloned_data: ?std.json.Value = if (e.err.data) |d|
                protocol.cloneJsonValue(arena, d) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.NestingTooDeep => return error.InvalidResponse,
                }
            else
                null;
            return .{
                .rpc_error = .{
                    .code = e.err.code,
                    .message = cloned_msg,
                    .data = cloned_data,
                },
            };
        },
        .result => |res| {
            var res_arena = res.arena;
            defer res_arena.deinit();

            var call_val = std.json.innerParseFromValue(
                protocol.CallToolResult,
                arena,
                res.value,
                .{ .ignore_unknown_fields = true, .allocate = .alloc_always },
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.InvalidResponse,
            };

            if (call_val.structuredContent) |sc| {
                call_val.structuredContent = protocol.cloneJsonValue(arena, sc) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.NestingTooDeep => return error.InvalidResponse,
                };
            }

            return .{ .ok = call_val };
        },
    }
}

fn sendNotification(self: *Client, method: []const u8, params: anytype) Transport.Error!void {
    try self.send_mutex.lock(self.io);
    defer self.send_mutex.unlock(self.io);

    try self.transport.sendNotification(self.io, method, params);
}

fn sendRequest(
    self: *Client,
    method: []const u8,
    params: anytype,
    timeout_ms: ?u64,
) (Transport.Error || Io.Timeout.Error)!ResponseOutcome {
    const id = self.next_id.fetchAdd(1, .monotonic);

    var pending_req: PendingRequest = .{};
    var registered = false;

    try self.mutex.lock(self.io);
    if (self.closed) {
        const err = self.terminal_error;
        self.mutex.unlock(self.io);
        return err;
    }
    self.pending.put(self.allocator, id, &pending_req) catch |err| {
        self.mutex.unlock(self.io);
        return err;
    };
    registered = true;
    self.mutex.unlock(self.io);

    defer {
        self.mutex.lockUncancelable(self.io);
        if (registered) {
            _ = self.pending.remove(id);
        }
        pending_req.deinitOutcome();
        self.mutex.unlock(self.io);
    }

    {
        try self.send_mutex.lock(self.io);
        defer self.send_mutex.unlock(self.io);
        try self.transport.sendRequest(self.io, .{ .integer = @intCast(id) }, method, params);
    }

    if (timeout_ms) |ms| {
        const timeout: Io.Timeout = .{
            .duration = .{
                .raw = .fromMilliseconds(@intCast(ms)),
                .clock = .awake,
            },
        };
        try pending_req.event.waitTimeout(self.io, timeout);
    } else {
        try pending_req.event.wait(self.io);
    }

    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    if (registered) {
        _ = self.pending.remove(id);
        registered = false;
    }
    const outcome = pending_req.outcome orelse return error.TransportClosed;
    pending_req.outcome = null;
    return outcome;
}

fn sendResultReply(self: *Client, id: json_rpc.RequestId, result: anytype) Transport.Error!void {
    try self.send_mutex.lock(self.io);
    defer self.send_mutex.unlock(self.io);

    try self.transport.sendResult(self.io, id, result);
}

fn sendErrorReply(self: *Client, id: json_rpc.RequestId, err: json_rpc.Error) Transport.Error!void {
    try self.send_mutex.lock(self.io);
    defer self.send_mutex.unlock(self.io);

    try self.transport.sendError(self.io, id, err);
}

fn failAllPending(self: *Client, terminal_err: Transport.Error) void {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);

    self.closed = true;
    self.terminal_error = terminal_err;
    var it = self.pending.valueIterator();
    while (it.next()) |req_ptr| {
        const req = req_ptr.*;
        req.outcome = .{ .transport_error = terminal_err };
        req.event.set(self.io);
    }
    self.pending.clearRetainingCapacity();
}

fn readerLoop(self: *Client) Io.Cancelable!void {
    var terminal_err: Transport.Error = error.TransportClosed;
    defer self.failAllPending(terminal_err);

    while (true) {
        var msg_arena = std.heap.ArenaAllocator.init(self.allocator);
        var arena_consumed = false;
        defer if (!arena_consumed) msg_arena.deinit();

        const message = self.transport.receive(msg_arena.allocator()) catch |err| switch (err) {
            error.Canceled => return error.Canceled,
            error.InvalidMessage => continue,
            error.TransportClosed, error.OutOfMemory => {
                terminal_err = error.TransportClosed;
                return;
            },
            error.SendFailed, error.ReceiveFailed => |e| {
                terminal_err = e;
                return;
            },
        };

        switch (message) {
            .response => |resp| {
                if (resp.id != .integer or resp.id.integer < 0) continue;
                const req_id: u64 = @intCast(resp.id.integer);

                self.mutex.lockUncancelable(self.io);
                defer self.mutex.unlock(self.io);

                if (self.pending.fetchRemove(req_id)) |kv| {
                    const req = kv.value;
                    switch (resp.payload) {
                        .result => |res_val| req.outcome = .{
                            .result = .{
                                .arena = msg_arena,
                                .value = res_val,
                            },
                        },
                        .@"error" => |rpc_err| req.outcome = .{
                            .rpc_error = .{
                                .arena = msg_arena,
                                .err = rpc_err,
                            },
                        },
                    }
                    arena_consumed = true;
                    req.event.set(self.io);
                }
            },
            .request => |req| {
                if (std.mem.eql(u8, req.method, "ping")) {
                    self.sendResultReply(req.id, struct {}{}) catch |err| switch (err) {
                        error.Canceled => return error.Canceled,
                        else => {},
                    };
                } else {
                    self.sendErrorReply(req.id, .{
                        .code = json_rpc.ErrorCode.method_not_found,
                        .message = "Method not found",
                    }) catch |err| switch (err) {
                        error.Canceled => return error.Canceled,
                        else => {},
                    };
                }
            },
            .notification => {},
        }
    }
}

// --- Tests ---

const MockTransport = @import("testing/MockTransport.zig");

test "Client initialize handshake negotiates supported version and rejects unsupported version" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // Supported version
    {
        var mock = MockTransport.init(allocator, io);
        defer mock.transport.deinit(io);

        const client = try Client.init(allocator, io, &mock.transport, .{});
        defer client.deinit();

        const ServerTask = struct {
            fn run(m: *MockTransport, task_io: Io, alloc: Allocator) !void {
                const req_raw = try m.popSentWait(task_io);
                defer alloc.free(req_raw);
                const parsed = try std.json.parseFromSlice(std.json.Value, alloc, req_raw, .{});
                defer parsed.deinit();
                try std.testing.expectEqualStrings("initialize", parsed.value.object.get("method").?.string);
                const id = parsed.value.object.get("id").?.integer;

                const reply = try std.fmt.allocPrint(alloc,
                    \\{{"jsonrpc":"2.0","id":{d},"result":{{"protocolVersion":"2024-11-05","capabilities":{{"tools":{{}}}},"serverInfo":{{"name":"mock","version":"1.0"}}}}}}
                , .{id});
                defer alloc.free(reply);
                try m.pushIncoming(task_io, reply);

                const notif_raw = try m.popSentWait(task_io);
                defer alloc.free(notif_raw);
                const notif = try std.json.parseFromSlice(std.json.Value, alloc, notif_raw, .{});
                defer notif.deinit();
                try std.testing.expectEqualStrings("notifications/initialized", notif.value.object.get("method").?.string);
                try std.testing.expect(notif.value.object.get("id") == null);
            }
        };

        var server_fut = try io.concurrent(ServerTask.run, .{ &mock, io, allocator });
        defer _ = server_fut.cancel(io) catch {};

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();

        const init_res = try client.initialize(arena.allocator());
        try std.testing.expectEqualStrings("2024-11-05", init_res.protocolVersion);
        try std.testing.expectEqualStrings("mock", init_res.serverInfo.?.name);
        try server_fut.await(io);
    }

    // Unsupported version
    {
        var mock = MockTransport.init(allocator, io);
        defer mock.transport.deinit(io);

        const client = try Client.init(allocator, io, &mock.transport, .{});
        defer client.deinit();

        const ServerTask = struct {
            fn run(m: *MockTransport, task_io: Io, alloc: Allocator) !void {
                const req_raw = try m.popSentWait(task_io);
                defer alloc.free(req_raw);
                const parsed = try std.json.parseFromSlice(std.json.Value, alloc, req_raw, .{});
                defer parsed.deinit();
                const id = parsed.value.object.get("id").?.integer;

                const reply = try std.fmt.allocPrint(alloc,
                    \\{{"jsonrpc":"2.0","id":{d},"result":{{"protocolVersion":"1999-01-01"}}}}
                , .{id});
                defer alloc.free(reply);
                try m.pushIncoming(task_io, reply);
            }
        };

        var server_fut = try io.concurrent(ServerTask.run, .{ &mock, io, allocator });
        defer _ = server_fut.cancel(io) catch {};

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();

        try std.testing.expectError(error.UnsupportedProtocolVersion, client.initialize(arena.allocator()));
        try server_fut.await(io);
    }
}

test "Client listTools paginates across pages via nextCursor" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var mock = MockTransport.init(allocator, io);
    defer mock.transport.deinit(io);

    const client = try Client.init(allocator, io, &mock.transport, .{});
    defer client.deinit();

    const ServerTask = struct {
        fn run(m: *MockTransport, task_io: Io, alloc: Allocator) !void {
            // Page 1
            {
                const req_raw = try m.popSentWait(task_io);
                defer alloc.free(req_raw);
                const parsed = try std.json.parseFromSlice(std.json.Value, alloc, req_raw, .{});
                defer parsed.deinit();
                const id = parsed.value.object.get("id").?.integer;

                const reply = try std.fmt.allocPrint(alloc,
                    \\{{"jsonrpc":"2.0","id":{d},"result":{{"tools":[{{"name":"t1","description":"first","inputSchema":{{"type":"object","properties":{{"a":{{"type":"string"}}}}}}}}],"nextCursor":"page2"}}}}
                , .{id});
                defer alloc.free(reply);
                try m.pushIncoming(task_io, reply);
            }
            // Page 2
            {
                const req_raw = try m.popSentWait(task_io);
                defer alloc.free(req_raw);
                const parsed = try std.json.parseFromSlice(std.json.Value, alloc, req_raw, .{});
                defer parsed.deinit();
                const id = parsed.value.object.get("id").?.integer;
                const cursor = parsed.value.object.get("params").?.object.get("cursor").?.string;
                try std.testing.expectEqualStrings("page2", cursor);

                const reply = try std.fmt.allocPrint(alloc,
                    \\{{"jsonrpc":"2.0","id":{d},"result":{{"tools":[{{"name":"t2","description":"second","inputSchema":{{"type":"object"}}}}],"nextCursor":""}}}}
                , .{id});
                defer alloc.free(reply);
                try m.pushIncoming(task_io, reply);
            }
        }
    };

    var server_fut = try io.concurrent(ServerTask.run, .{ &mock, io, allocator });
    defer _ = server_fut.cancel(io) catch {};

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const tools = try client.listTools(arena.allocator());

    try server_fut.await(io);
    try std.testing.expectEqual(@as(usize, 2), tools.len);
    try std.testing.expectEqualStrings("t1", tools[0].name);
    try std.testing.expectEqualStrings("t2", tools[1].name);
    try std.testing.expect(tools[0].inputSchema.object.get("properties") != null);
}

test "Client multiplexes concurrent tools/call out-of-order and handles ping, unknown request, notifications" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var mock = MockTransport.init(allocator, io);
    defer mock.transport.deinit(io);

    const client = try Client.init(allocator, io, &mock.transport, .{});
    defer client.deinit();

    const ServerTask = struct {
        fn run(m: *MockTransport, task_io: Io, alloc: Allocator) !void {
            // Wait for two concurrent tool call requests
            const raw1 = try m.popSentWait(task_io);
            defer alloc.free(raw1);
            const raw2 = try m.popSentWait(task_io);
            defer alloc.free(raw2);

            const p1 = try std.json.parseFromSlice(std.json.Value, alloc, raw1, .{});
            defer p1.deinit();
            const p2 = try std.json.parseFromSlice(std.json.Value, alloc, raw2, .{});
            defer p2.deinit();

            const id1 = p1.value.object.get("id").?.integer;
            const name1 = p1.value.object.get("params").?.object.get("name").?.string;
            const id2 = p2.value.object.get("id").?.integer;
            const name2 = p2.value.object.get("params").?.object.get("name").?.string;

            // Inject notification (should be ignored)
            try m.pushIncoming(task_io,
                \\{"jsonrpc":"2.0","method":"notifications/progress","params":{"progress":50}}
            );

            // Inject server ping request -> expect {} reply
            try m.pushIncoming(task_io,
                \\{"jsonrpc":"2.0","id":"srv-ping","method":"ping"}
            );
            const ping_reply_raw = try m.popSentWait(task_io);
            defer alloc.free(ping_reply_raw);
            const ping_reply = try std.json.parseFromSlice(std.json.Value, alloc, ping_reply_raw, .{});
            defer ping_reply.deinit();
            try std.testing.expectEqualStrings("srv-ping", ping_reply.value.object.get("id").?.string);
            try std.testing.expect(ping_reply.value.object.get("result").? == .object);

            // Inject unknown server request -> expect -32601 reply
            try m.pushIncoming(task_io,
                \\{"jsonrpc":"2.0","id":999,"method":"sampling/createMessage"}
            );
            const unk_reply_raw = try m.popSentWait(task_io);
            defer alloc.free(unk_reply_raw);
            const unk_reply = try std.json.parseFromSlice(std.json.Value, alloc, unk_reply_raw, .{});
            defer unk_reply.deinit();
            try std.testing.expectEqual(@as(i64, 999), unk_reply.value.object.get("id").?.integer);
            try std.testing.expectEqual(@as(i64, -32601), unk_reply.value.object.get("error").?.object.get("code").?.integer);

            // Also inject a malformed negative-id response (must not crash)
            try m.pushIncoming(task_io,
                \\{"jsonrpc":"2.0","id":-5,"result":{}}
            );

            // Reply out of order: second request first, then first request
            const r2 = try std.fmt.allocPrint(alloc,
                \\{{"jsonrpc":"2.0","id":{d},"result":{{"content":[{{"type":"text","text":"res:{s}"}}]}}}}
            , .{ id2, name2 });
            defer alloc.free(r2);
            try m.pushIncoming(task_io, r2);

            const r1 = try std.fmt.allocPrint(alloc,
                \\{{"jsonrpc":"2.0","id":{d},"result":{{"content":[{{"type":"text","text":"res:{s}"}}]}}}}
            , .{ id1, name1 });
            defer alloc.free(r1);
            try m.pushIncoming(task_io, r1);
        }
    };

    var server_fut = try io.concurrent(ServerTask.run, .{ &mock, io, allocator });
    defer _ = server_fut.cancel(io) catch {};

    const Caller = struct {
        fn call(c: *Client, alloc: Allocator, tool_name: []const u8) ![]u8 {
            var arena = std.heap.ArenaAllocator.init(alloc);
            defer arena.deinit();
            const res = try c.callTool(arena.allocator(), tool_name, .{ .object = .empty });
            return try alloc.dupe(u8, res.ok.content[0].text.text);
        }
    };

    var f1 = try io.concurrent(Caller.call, .{ client, allocator, "alpha" });
    var awaited1 = false;
    defer if (!awaited1) if (f1.cancel(io)) |s| allocator.free(s) else |_| {};

    var f2 = try io.concurrent(Caller.call, .{ client, allocator, "beta" });
    var awaited2 = false;
    defer if (!awaited2) if (f2.cancel(io)) |s| allocator.free(s) else |_| {};

    const out1 = blk: {
        awaited1 = true;
        break :blk try f1.await(io);
    };
    defer allocator.free(out1);
    const out2 = blk: {
        awaited2 = true;
        break :blk try f2.await(io);
    };
    defer allocator.free(out2);

    try server_fut.await(io);
    try std.testing.expectEqualStrings("res:alpha", out1);
    try std.testing.expectEqualStrings("res:beta", out2);
}

test "Client request timeout cleans up pending map and late response without leaks" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var mock = MockTransport.init(allocator, io);
    defer mock.transport.deinit(io);

    const client = try Client.init(allocator, io, &mock.transport, .{
        .call_timeout_ms = 20,
    });
    defer client.deinit();

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    try std.testing.expectError(error.Timeout, client.callTool(arena.allocator(), "slow", .null));

    // Late response arriving after timeout must be discarded cleanly without leaking
    const req_raw = try mock.popSentWait(io);
    defer allocator.free(req_raw);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, req_raw, .{});
    defer parsed.deinit();
    const id = parsed.value.object.get("id").?.integer;

    const late_reply = try std.fmt.allocPrint(allocator,
        \\{{"jsonrpc":"2.0","id":{d},"result":{{"content":[{{"type":"text","text":"late"}}]}}}}
    , .{id});
    defer allocator.free(late_reply);
    try mock.pushIncoming(io, late_reply);

    // Yield briefly so readerLoop processes the late reply before deinit
    try io.sleep(.fromMilliseconds(15), .awake);
}

test "Client abrupt transport EOF wakes pending callers with error.TransportClosed" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var mock = MockTransport.init(allocator, io);
    defer mock.transport.deinit(io);

    const client = try Client.init(allocator, io, &mock.transport, .{
        .call_timeout_ms = 5_000,
    });
    defer client.deinit();

    const Caller = struct {
        fn call(c: *Client, alloc: Allocator) !void {
            var arena = std.heap.ArenaAllocator.init(alloc);
            defer arena.deinit();
            _ = try c.callTool(arena.allocator(), "wait_forever", .null);
        }
    };

    var f = try io.concurrent(Caller.call, .{ client, allocator });
    defer _ = f.cancel(io) catch {};

    const sent = try mock.popSentWait(io);
    allocator.free(sent);

    // Abruptly close transport
    mock.transport.close(io);

    try std.testing.expectError(error.TransportClosed, f.await(io));
}

test "Client listTools OOM FailingAllocator sweep across 2-page pagination leaks nothing" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const ServerTask = struct {
        fn run(m: *MockTransport, task_io: Io, alloc: Allocator) void {
            // Page 1
            const req1 = m.popSentWait(task_io) catch return;
            defer alloc.free(req1);
            const p1 = std.json.parseFromSlice(std.json.Value, alloc, req1, .{}) catch return;
            defer p1.deinit();
            const id1 = p1.value.object.get("id").?.integer;

            const r1 = std.fmt.allocPrint(alloc,
                \\{{"jsonrpc":"2.0","id":{d},"result":{{"tools":[{{"name":"t1","description":"first","inputSchema":{{"type":"object","properties":{{"a":{{"type":"string"}}}}}}}}],"nextCursor":"page2"}}}}
            , .{id1}) catch return;
            defer alloc.free(r1);
            m.pushIncoming(task_io, r1) catch return;

            // Page 2
            const req2 = m.popSentWait(task_io) catch return;
            defer alloc.free(req2);
            const p2 = std.json.parseFromSlice(std.json.Value, alloc, req2, .{}) catch return;
            defer p2.deinit();
            const id2 = p2.value.object.get("id").?.integer;

            const r2 = std.fmt.allocPrint(alloc,
                \\{{"jsonrpc":"2.0","id":{d},"result":{{"tools":[{{"name":"t2","description":"second","inputSchema":{{"type":"object"}}}}]}}}}
            , .{id2}) catch return;
            defer alloc.free(r2);
            m.pushIncoming(task_io, r2) catch return;
        }
    };

    var reached_success = false;
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var mock = MockTransport.init(allocator, io);
        defer mock.transport.deinit(io);

        const client = try Client.init(allocator, io, &mock.transport, .{});
        defer client.deinit();

        var server_fut = try io.concurrent(ServerTask.run, .{ &mock, io, allocator });
        defer server_fut.await(io);

        var backing_arena = std.heap.ArenaAllocator.init(allocator);
        defer backing_arena.deinit();
        var failing = std.testing.FailingAllocator.init(backing_arena.allocator(), .{ .fail_index = fail_index });
        if (client.listTools(failing.allocator())) |tools| {
            try std.testing.expectEqual(@as(usize, 2), tools.len);
            reached_success = true;
            break;
        } else |err| {
            try std.testing.expect(failing.has_induced_failure);
            try std.testing.expectEqual(error.OutOfMemory, err);
            mock.transport.close(io);
        }
    }
    try std.testing.expect(reached_success);
}

test "Client readerLoop OOM during parseFromSlice fails pending calls immediately without waiting for timeout" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var mock = MockTransport.init(allocator, io);
    defer mock.transport.deinit(io);

    // Allocations using client's allocator:
    // 0: allocator.create(Client)
    // 1: self.pending.put(self.allocator, ...)
    // 2+: self.transport.receive(self.allocator) -> std.json.parseFromSlice triggers OOM
    var failing = std.testing.FailingAllocator.init(allocator, .{ .fail_index = 2 });
    const client = try Client.init(failing.allocator(), io, &mock.transport, .{
        .call_timeout_ms = 30_000,
    });
    defer client.deinit();

    const ServerTask = struct {
        fn run(m: *MockTransport, task_io: Io, alloc: Allocator) !void {
            const req_raw = try m.popSentWait(task_io);
            defer alloc.free(req_raw);
            const parsed = try std.json.parseFromSlice(std.json.Value, alloc, req_raw, .{});
            defer parsed.deinit();
            const id = parsed.value.object.get("id").?.integer;

            const reply = try std.fmt.allocPrint(alloc,
                \\{{"jsonrpc":"2.0","id":{d},"result":{{"content":[{{"type":"text","text":"ok"}}]}}}}
            , .{id});
            defer alloc.free(reply);
            try m.pushIncoming(task_io, reply);
        }
    };

    var server_fut = try io.concurrent(ServerTask.run, .{ &mock, io, allocator });
    defer _ = server_fut.cancel(io) catch {};

    const start_ts = Io.Clock.awake.now(io);
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    try std.testing.expectError(error.TransportClosed, client.callTool(arena.allocator(), "oom_test", .null));
    const elapsed_ms = start_ts.durationTo(Io.Clock.awake.now(io)).toMilliseconds();

    try server_fut.await(io);
    try std.testing.expect(elapsed_ms < 5_000);
}

test "Client listTools rejects length-2 cursor cycle, enforces page cap, and rejects deeply nested inputSchema" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. Length-2 cursor cycle ("a" -> "b" -> "a")
    {
        var mock = MockTransport.init(allocator, io);
        defer mock.transport.deinit(io);

        const client = try Client.init(allocator, io, &mock.transport, .{});
        defer client.deinit();

        const CycleServer = struct {
            fn run(m: *MockTransport, task_io: Io, alloc: Allocator) void {
                const cursors = [_][]const u8{ "a", "b", "a" };
                for (cursors) |next_cursor| {
                    const req = m.popSentWait(task_io) catch return;
                    defer alloc.free(req);
                    const p = std.json.parseFromSlice(std.json.Value, alloc, req, .{}) catch return;
                    defer p.deinit();
                    const id = p.value.object.get("id").?.integer;
                    const reply = std.fmt.allocPrint(alloc,
                        \\{{"jsonrpc":"2.0","id":{d},"result":{{"tools":[],"nextCursor":"{s}"}}}}
                    , .{ id, next_cursor }) catch return;
                    defer alloc.free(reply);
                    m.pushIncoming(task_io, reply) catch return;
                }
            }
        };

        var fut = try io.concurrent(CycleServer.run, .{ &mock, io, allocator });
        defer {
            mock.transport.close(io);
            fut.await(io);
        }

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        try std.testing.expectError(error.InvalidResponse, client.listTools(arena.allocator()));
    }

    // 2. Exceeding max_list_tools_pages
    {
        var mock = MockTransport.init(allocator, io);
        defer mock.transport.deinit(io);

        const client = try Client.init(allocator, io, &mock.transport, .{ .max_list_tools_pages = 2 });
        defer client.deinit();

        const EndlessServer = struct {
            fn run(m: *MockTransport, task_io: Io, alloc: Allocator) void {
                for (0..3) |page| {
                    const req = m.popSentWait(task_io) catch return;
                    defer alloc.free(req);
                    const p = std.json.parseFromSlice(std.json.Value, alloc, req, .{}) catch return;
                    defer p.deinit();
                    const id = p.value.object.get("id").?.integer;
                    const reply = std.fmt.allocPrint(alloc,
                        \\{{"jsonrpc":"2.0","id":{d},"result":{{"tools":[],"nextCursor":"p{d}"}}}}
                    , .{ id, page }) catch return;
                    defer alloc.free(reply);
                    m.pushIncoming(task_io, reply) catch return;
                }
            }
        };

        var fut = try io.concurrent(EndlessServer.run, .{ &mock, io, allocator });
        defer {
            mock.transport.close(io);
            fut.await(io);
        }

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        try std.testing.expectError(error.InvalidResponse, client.listTools(arena.allocator()));
    }

    // 3. Deeply nested inputSchema exceeds cloneJsonValue depth cap
    {
        var mock = MockTransport.init(allocator, io);
        defer mock.transport.deinit(io);

        const client = try Client.init(allocator, io, &mock.transport, .{});
        defer client.deinit();

        const DeepServer = struct {
            fn run(m: *MockTransport, task_io: Io, alloc: Allocator) void {
                const req = m.popSentWait(task_io) catch return;
                defer alloc.free(req);
                const p = std.json.parseFromSlice(std.json.Value, alloc, req, .{}) catch return;
                defer p.deinit();
                const id = p.value.object.get("id").?.integer;

                var buf: std.ArrayList(u8) = .empty;
                defer buf.deinit(alloc);
                var id_buf: [32]u8 = undefined;
                const prefix = std.fmt.bufPrint(&id_buf, "{d}", .{id}) catch return;
                buf.appendSlice(alloc, "{\"jsonrpc\":\"2.0\",\"id\":") catch return;
                buf.appendSlice(alloc, prefix) catch return;
                buf.appendSlice(alloc, ",\"result\":{\"tools\":[{\"name\":\"deep\",\"inputSchema\":") catch return;
                for (0..70) |_| buf.appendSlice(alloc, "{\"a\":") catch return;
                buf.appendSlice(alloc, "1") catch return;
                for (0..70) |_| buf.append(alloc, '}') catch return;
                buf.appendSlice(alloc, "}]}}") catch return;
                m.pushIncoming(task_io, buf.items) catch return;
            }
        };

        var fut = try io.concurrent(DeepServer.run, .{ &mock, io, allocator });
        defer {
            mock.transport.close(io);
            fut.await(io);
        }

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        try std.testing.expectError(error.InvalidResponse, client.listTools(arena.allocator()));
    }
}

test "Client initialize and callTool OOM cleanup across ok and rpc_error" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const ReplyMode = enum { init_ok, call_ok, call_rpc_error };

    const ServerTask = struct {
        fn run(m: *MockTransport, task_io: Io, alloc: Allocator, mode: ReplyMode) void {
            const req = m.popSentWait(task_io) catch return;
            defer alloc.free(req);
            const parsed = std.json.parseFromSlice(std.json.Value, alloc, req, .{}) catch return;
            defer parsed.deinit();
            const id = parsed.value.object.get("id").?.integer;

            const reply = switch (mode) {
                .init_ok => std.fmt.allocPrint(alloc,
                    \\{{"jsonrpc":"2.0","id":{d},"result":{{"protocolVersion":"2025-06-18","capabilities":{{"tools":{{"listChanged":true}}}},"serverInfo":{{"name":"srv","version":"1.0"}}}}}}
                , .{id}),
                .call_ok => std.fmt.allocPrint(alloc,
                    \\{{"jsonrpc":"2.0","id":{d},"result":{{"content":[{{"type":"text","text":"hello"}},{{"type":"image","data":"AAAA","mimeType":"image/png"}}],"structuredContent":{{"nested":{{"k":"v"}}}},"isError":false}}}}
                , .{id}),
                .call_rpc_error => std.fmt.allocPrint(alloc,
                    \\{{"jsonrpc":"2.0","id":{d},"error":{{"code":-32602,"message":"bad tool arguments"}}}}
                , .{id}),
            } catch return;
            defer alloc.free(reply);
            m.pushIncoming(task_io, reply) catch return;

            // Consume notifications/initialized sent after successful initialize
            if (mode == .init_ok) {
                if (m.popSentWait(task_io)) |notif| {
                    alloc.free(notif);
                } else |_| {}
            }
        }
    };

    inline for (.{ ReplyMode.init_ok, ReplyMode.call_ok, ReplyMode.call_rpc_error }) |mode| {
        var fail_idx: usize = 0;
        while (true) : (fail_idx += 1) {
            var mock = MockTransport.init(allocator, io);
            defer mock.transport.deinit(io);

            const client = try Client.init(allocator, io, &mock.transport, .{});
            defer client.deinit();

            var server_fut = try io.concurrent(ServerTask.run, .{ &mock, io, allocator, mode });
            defer {
                mock.transport.close(io);
                server_fut.await(io);
            }

            var backing_arena = std.heap.ArenaAllocator.init(allocator);
            defer backing_arena.deinit();
            var failing_arena = std.testing.FailingAllocator.init(backing_arena.allocator(), .{ .fail_index = fail_idx });

            switch (mode) {
                .init_ok => {
                    const res = client.initialize(failing_arena.allocator()) catch |err| {
                        try std.testing.expect(failing_arena.has_induced_failure);
                        try std.testing.expectEqual(error.OutOfMemory, err);
                        continue;
                    };
                    try std.testing.expectEqualStrings("srv", res.serverInfo.?.name);
                },
                .call_ok => {
                    const outcome = client.callTool(failing_arena.allocator(), "echo", .{ .object = .empty }) catch |err| {
                        try std.testing.expect(failing_arena.has_induced_failure);
                        try std.testing.expectEqual(error.OutOfMemory, err);
                        continue;
                    };
                    try std.testing.expectEqual(@as(usize, 2), outcome.ok.content.len);
                    try std.testing.expectEqualStrings("hello", outcome.ok.content[0].text.text);
                },
                .call_rpc_error => {
                    const outcome = client.callTool(failing_arena.allocator(), "echo", .{ .object = .empty }) catch |err| {
                        try std.testing.expect(failing_arena.has_induced_failure);
                        try std.testing.expectEqual(error.OutOfMemory, err);
                        continue;
                    };
                    try std.testing.expectEqual(@as(i64, -32602), outcome.rpc_error.code);
                    try std.testing.expectEqualStrings("bad tool arguments", outcome.rpc_error.message);
                },
            }
            break;
        }
    }
}

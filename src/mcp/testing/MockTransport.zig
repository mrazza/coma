//! In-memory mock `mcp.Transport` for testing MCP clients without spawning subprocesses.

const std = @import("std");
const common = @import("common");
const Transport = @import("../Transport.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const json_rpc = common.json_rpc;

const MockTransport = @This();

pub const MethodReply = struct {
    method: []const u8,
    response: []const u8,
};

allocator: Allocator,
io: Io,
transport: Transport,
mutex: Io.Mutex = .init,
recv_cond: Io.Condition = .init,
sent_cond: Io.Condition = .init,
closed: bool = false,
sent: std.ArrayList([]u8) = .empty,
inbox: std.ArrayList([]u8) = .empty,
/// Optional declarative replies pushed to `inbox` automatically whenever a sent
/// JSON-RPC message matches `method`.
auto_replies: []const MethodReply = &.{},

const vtable: Transport.VTable = .{
    .send = sendImpl,
    .receive = receiveImpl,
    .close = closeImpl,
    .deinit = deinitImpl,
};

/// Initializes a new in-memory `MockTransport`.
/// Call `transport.deinit(io)` when done.
pub fn init(allocator: Allocator, io: Io) MockTransport {
    return .{
        .allocator = allocator,
        .io = io,
        .transport = .{ .vtable = &vtable },
    };
}

/// Pushes a raw JSON-RPC message into the incoming queue to be returned by `receive`.
pub fn pushIncoming(self: *MockTransport, io: Io, msg: []const u8) !void {
    const copy = try self.allocator.dupe(u8, msg);
    errdefer self.allocator.free(copy);

    self.mutex.lockUncancelable(io);
    defer self.mutex.unlock(io);
    try self.inbox.append(self.allocator, copy);
    self.recv_cond.signal(io);
}

/// Blocks until a message has been sent through the transport and returns the serialized JSON.
/// Caller owns the returned slice and must free it with `self.allocator`.
pub fn popSentWait(self: *MockTransport, io: Io) ![]u8 {
    self.mutex.lockUncancelable(io);
    defer self.mutex.unlock(io);
    while (self.sent.items.len == 0) {
        if (self.closed) return error.TransportClosed;
        try self.sent_cond.wait(io, &self.mutex);
    }
    return self.sent.orderedRemove(0);
}

fn findAutoReply(replies: []const MethodReply, serialized_msg: []const u8) ?[]const u8 {
    if (replies.len == 0) return null;
    const key = "\"method\":\"";
    const start_idx = std.mem.indexOf(u8, serialized_msg, key) orelse return null;
    const method_start = start_idx + key.len;
    const method_end_rel = std.mem.indexOfScalar(u8, serialized_msg[method_start..], '"') orelse return null;
    const method = serialized_msg[method_start .. method_start + method_end_rel];
    for (replies) |entry| {
        if (std.mem.eql(u8, entry.method, method)) return entry.response;
    }
    return null;
}

fn sendImpl(t: *Transport, io: Io, payload: Transport.JsonPayload) Transport.Error!void {
    const self: *MockTransport = @fieldParentPtr("transport", t);
    const copy = try common.json.stringifyAlloc(self.allocator, payload, .{});
    errdefer self.allocator.free(copy);

    self.mutex.lockUncancelable(io);
    defer self.mutex.unlock(io);
    if (self.closed) {
        return error.TransportClosed;
    }

    const reply_copy: ?[]u8 = if (findAutoReply(self.auto_replies, copy)) |resp|
        try self.allocator.dupe(u8, resp)
    else
        null;
    errdefer if (reply_copy) |r| self.allocator.free(r);

    try self.sent.append(self.allocator, copy);
    self.sent_cond.signal(io);

    if (reply_copy) |r| {
        self.inbox.append(self.allocator, r) catch |err| {
            // `copy` is already owned by `self.sent`; avoid double-free via `errdefer` above.
            _ = self.sent.pop();
            return err;
        };
        self.recv_cond.signal(io);
    }
}

fn receiveImpl(t: *Transport, arena: Allocator) Transport.Error!json_rpc.IncomingMessage {
    const self: *MockTransport = @fieldParentPtr("transport", t);
    const io = self.io;

    self.mutex.lockUncancelable(io);
    defer self.mutex.unlock(io);

    while (self.inbox.items.len == 0) {
        if (self.closed) return error.TransportClosed;
        try self.recv_cond.wait(io, &self.mutex);
    }

    const raw = self.inbox.orderedRemove(0);
    defer self.allocator.free(raw);

    const json_val = std.json.parseFromSliceLeaky(
        std.json.Value,
        arena,
        raw,
        .{ .allocate = .alloc_always },
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidMessage,
    };

    return json_rpc.parseIncomingMessage(json_val) catch return error.InvalidMessage;
}

fn closeImpl(t: *Transport, io: Io) void {
    const self: *MockTransport = @fieldParentPtr("transport", t);
    self.mutex.lockUncancelable(io);
    defer self.mutex.unlock(io);
    self.closed = true;
    self.recv_cond.broadcast(io);
    self.sent_cond.broadcast(io);
}

fn deinitImpl(t: *Transport, io: Io) void {
    const self: *MockTransport = @fieldParentPtr("transport", t);
    closeImpl(t, io);
    for (self.sent.items) |s| self.allocator.free(s);
    self.sent.deinit(self.allocator);
    for (self.inbox.items) |m| self.allocator.free(m);
    self.inbox.deinit(self.allocator);
}

test "MockTransport auto_replies pushes matching response and send on closed transport returns TransportClosed" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var mock = MockTransport.init(allocator, io);
    defer mock.transport.deinit(io);
    mock.auto_replies = &.{
        .{ .method = "ping", .response = "{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"ok\":true}}" },
    };

    try mock.transport.sendRequest(io, .{ .integer = 1 }, @as([]const u8, "ping"), struct {}{});

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const msg = try mock.transport.receive(arena.allocator());
    try std.testing.expect(msg == .response);
    try std.testing.expect(msg.response.id.eql(.{ .integer = 1 }));

    mock.transport.close(io);
    try std.testing.expectError(
        error.TransportClosed,
        mock.transport.sendRequest(io, .{ .integer = 2 }, @as([]const u8, "ping"), struct {}{}),
    );
}

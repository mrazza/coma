//! Pluggable JSON-RPC message transport interface for MCP clients.

const std = @import("std");
const common = @import("common");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const json_rpc = common.json_rpc;

const Transport = @This();

pub const Error = error{
    TransportClosed,
    SendFailed,
    ReceiveFailed,
    /// Received frame was malformed JSON or not a valid JSON-RPC 2.0 message.
    InvalidMessage,
} || Allocator.Error || Io.Cancelable;

/// Type-erased JSON-serializable payload passed across the internal `Transport.VTable` boundary.
pub const JsonPayload = struct {
    ptr: *const anyopaque,
    stringify_fn: *const fn (ptr: *const anyopaque, jw: *std.json.Stringify) std.json.Stringify.Error!void,
    /// True when the outgoing payload is a JSON-RPC request expecting a response.
    expects_response: bool = false,

    pub fn init(ptr: anytype) JsonPayload {
        const Ptr = @TypeOf(ptr);
        return .{
            .ptr = ptr,
            .stringify_fn = struct {
                fn call(raw: *const anyopaque, jw: *std.json.Stringify) std.json.Stringify.Error!void {
                    const typed: Ptr = @ptrCast(@alignCast(raw));
                    try jw.write(typed.*);
                }
            }.call,
        };
    }

    pub fn jsonStringify(self: JsonPayload, jw: *std.json.Stringify) std.json.Stringify.Error!void {
        try self.stringify_fn(self.ptr, jw);
    }
};

vtable: *const VTable,

pub const VTable = struct {
    send: *const fn (self: *Transport, io: Io, payload: JsonPayload) Error!void,
    receive: *const fn (self: *Transport, arena: Allocator) Error!json_rpc.IncomingMessage,
    close: *const fn (self: *Transport, io: Io) void,
    deinit: *const fn (self: *Transport, io: Io) void,
    /// Optional hook invoked by `Client.initialize` once the server negotiates a protocol version.
    set_protocol_version: ?*const fn (self: *Transport, io: Io, version: []const u8) Allocator.Error!void = null,
};

/// Sends a JSON-RPC 2.0 request envelope over the transport.
pub fn sendRequest(
    self: *Transport,
    io: Io,
    id: json_rpc.RequestId,
    method: anytype,
    params: anytype,
) Error!void {
    const req = json_rpc.Request(@TypeOf(method), @TypeOf(params)){
        .id = id,
        .method = method,
        .params = params,
    };
    var payload = JsonPayload.init(&req);
    payload.expects_response = true;
    return self.vtable.send(self, io, payload);
}

/// Sends a JSON-RPC 2.0 notification envelope over the transport.
pub fn sendNotification(
    self: *Transport,
    io: Io,
    method: anytype,
    params: anytype,
) Error!void {
    const notif = json_rpc.Notification(@TypeOf(method), @TypeOf(params)){
        .method = method,
        .params = params,
    };
    return self.vtable.send(self, io, JsonPayload.init(&notif));
}

/// Sends a JSON-RPC 2.0 success response envelope over the transport.
pub fn sendResult(
    self: *Transport,
    io: Io,
    id: json_rpc.RequestId,
    result: anytype,
) Error!void {
    const resp = json_rpc.ResultResponse(@TypeOf(result)){
        .id = id,
        .result = result,
    };
    return self.vtable.send(self, io, JsonPayload.init(&resp));
}

/// Sends a JSON-RPC 2.0 error response envelope over the transport.
pub fn sendError(
    self: *Transport,
    io: Io,
    id: json_rpc.RequestId,
    err: json_rpc.Error,
) Error!void {
    const resp = json_rpc.ErrorResponse{
        .id = id,
        .@"error" = err,
    };
    return self.vtable.send(self, io, JsonPayload.init(&resp));
}

/// Receives and parses the next JSON-RPC 2.0 message into the caller-provided `arena`.
/// Returns `error.TransportClosed` on clean EOF and `error.InvalidMessage` on malformed frames.
/// All slices and `std.json.Value` nodes in the returned `IncomingMessage` live in `arena`.
pub fn receive(self: *Transport, arena: Allocator) Error!json_rpc.IncomingMessage {
    return self.vtable.receive(self, arena);
}

/// Notifies the transport of the negotiated MCP protocol version (if supported by the transport).
pub fn setProtocolVersion(self: *Transport, io: Io, version: []const u8) Allocator.Error!void {
    if (self.vtable.set_protocol_version) |f| {
        try f(self, io, version);
    }
}

/// Idempotently closes the transport and unblocks any active `receive` call.
pub fn close(self: *Transport, io: Io) void {
    self.vtable.close(self, io);
}

/// Closes the transport (if still open) and frees all transport resources.
pub fn deinit(self: *Transport, io: Io) void {
    self.vtable.deinit(self, io);
}

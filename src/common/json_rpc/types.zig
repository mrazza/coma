//! Shared JSON-RPC 2.0 wire types and incoming message classifier.
//!
//! See https://www.jsonrpc.org/specification

const std = @import("std");
const json = @import("../json.zig");

const Allocator = std.mem.Allocator;

/// JSON-RPC 2.0 request/response identifier.
///
/// An identifier established by the sender that MUST contain a string, an integer, or null.
pub const RequestId = union(enum) {
    integer: i64,
    string: []const u8,
    null,

    pub fn eql(a: RequestId, b: RequestId) bool {
        if (@as(std.meta.Tag(RequestId), a) != @as(std.meta.Tag(RequestId), b)) return false;
        return switch (a) {
            .integer => |v| v == b.integer,
            .string => |v| std.mem.eql(u8, v, b.string),
            .null => true,
        };
    }

    pub fn jsonStringify(self: RequestId, jw: anytype) !void {
        switch (self) {
            .null => try jw.write(null),
            inline else => |payload| try jw.write(payload),
        }
    }

    pub fn jsonParse(allocator: Allocator, source: anytype, options: std.json.ParseOptions) !RequestId {
        switch (try source.peekNextTokenType()) {
            .null, .string, .number => {},
            else => return error.UnexpectedToken,
        }
        const default_alloc_mode: std.json.AllocWhen = if (@TypeOf(source) == *std.json.Scanner) .alloc_if_needed else .alloc_always;
        const token = try source.nextAllocMax(
            allocator,
            options.allocate orelse default_alloc_mode,
            options.max_value_len orelse std.json.default_max_value_len,
        );
        return switch (token) {
            .null => .null,
            .string, .allocated_string => |s| .{ .string = s },
            .number => |s| .{
                .integer = std.fmt.parseInt(i64, s, 10) catch return error.UnexpectedToken,
            },
            .allocated_number => |s| {
                defer allocator.free(s);
                return .{
                    .integer = std.fmt.parseInt(i64, s, 10) catch return error.UnexpectedToken,
                };
            },
            else => error.UnexpectedToken,
        };
    }

    pub fn jsonParseFromValue(_: Allocator, source: std.json.Value, _: std.json.ParseOptions) !RequestId {
        return switch (source) {
            .integer => |i| .{ .integer = i },
            .string => |s| .{ .string = s },
            .null => .null,
            else => error.UnexpectedToken,
        };
    }
};

/// Standard JSON-RPC 2.0 error codes.
pub const ErrorCode = struct {
    /// Invalid JSON was received by the server.
    pub const parse_error: i64 = -32700;
    /// The JSON sent is not a valid Request object.
    pub const invalid_request: i64 = -32600;
    /// The method does not exist or is not available.
    pub const method_not_found: i64 = -32601;
    /// Invalid method parameter(s).
    pub const invalid_params: i64 = -32602;
    /// Internal JSON-RPC error.
    pub const internal_error: i64 = -32603;
};

/// JSON-RPC 2.0 error payload object.
pub const Error = struct {
    /// Error code indicating the error type that occurred.
    code: i64,
    /// Short description of the error.
    message: []const u8,
    /// Optional additional structured error data (omitted when null).
    data: ?std.json.Value = null,

    pub fn jsonStringify(self: Error, jw: anytype) !void {
        try jw.beginObject();
        try json.stringifyFields(self, jw);
        try jw.endObject();
    }
};

/// Outgoing JSON-RPC 2.0 request envelope.
///
/// Emits `"jsonrpc": "2.0"` and omits `"params"` when `ParamsType` is optional and `null`.
pub fn Request(comptime MethodType: type, comptime ParamsType: type) type {
    return struct {
        jsonrpc: []const u8 = "2.0",
        id: RequestId,
        method: MethodType,
        params: ParamsType,

        pub fn jsonStringify(self: @This(), jw: anytype) !void {
            try jw.beginObject();
            try json.stringifyFields(self, jw);
            try jw.endObject();
        }
    };
}

/// Outgoing JSON-RPC 2.0 notification envelope.
///
/// Emits `"jsonrpc": "2.0"` and omits `"params"` when `ParamsType` is optional and `null`.
pub fn Notification(comptime MethodType: type, comptime ParamsType: type) type {
    return struct {
        jsonrpc: []const u8 = "2.0",
        method: MethodType,
        params: ParamsType,

        pub fn jsonStringify(self: @This(), jw: anytype) !void {
            try jw.beginObject();
            try json.stringifyFields(self, jw);
            try jw.endObject();
        }
    };
}

/// Outgoing JSON-RPC 2.0 success response envelope.
pub fn ResultResponse(comptime ResultType: type) type {
    return struct {
        jsonrpc: []const u8 = "2.0",
        id: RequestId,
        result: ResultType,
    };
}

/// Outgoing JSON-RPC 2.0 error response envelope.
pub const ErrorResponse = struct {
    jsonrpc: []const u8 = "2.0",
    id: RequestId,
    @"error": Error,
};

/// Classified incoming JSON-RPC 2.0 message borrowing slices/values from a `std.json.Value` tree.
pub const IncomingMessage = union(enum) {
    response: struct {
        id: RequestId,
        payload: union(enum) {
            result: std.json.Value,
            @"error": Error,
        },
    },
    request: struct {
        id: RequestId,
        method: []const u8,
        params: ?std.json.Value,
    },
    notification: struct {
        method: []const u8,
        params: ?std.json.Value,
    },
};

/// Errors returned when validating and classifying a parsed JSON value as a JSON-RPC 2.0 message.
pub const ParseMessageError = error{
    /// The `"jsonrpc"` field was missing, not a string, or not equal to `"2.0"`.
    InvalidJsonRpcVersion,
    /// The JSON value is not a valid JSON-RPC 2.0 request, notification, or response object.
    InvalidMessage,
};

/// Owning handle returned by `JsonRpcReader.readMessage`, pairing the classified
/// `IncomingMessage` with the `std.json.Parsed` arena backing all borrowed slices/values.
pub const ParsedMessage = struct {
    parsed: std.json.Parsed(std.json.Value),
    message: IncomingMessage,

    pub fn deinit(self: ParsedMessage) void {
        self.parsed.deinit();
    }
};

/// Classifies an incoming JSON-RPC 2.0 `std.json.Value` without performing heap allocations.
pub fn parseIncomingMessage(value: std.json.Value) ParseMessageError!IncomingMessage {
    if (value != .object) return error.InvalidMessage;
    const obj = value.object;

    const version_val = obj.get("jsonrpc") orelse return error.InvalidJsonRpcVersion;
    if (version_val != .string or !std.mem.eql(u8, version_val.string, "2.0")) {
        return error.InvalidJsonRpcVersion;
    }

    if (obj.get("method")) |method_val| {
        if (method_val != .string) return error.InvalidMessage;
        const params = obj.get("params");
        if (params) |p| switch (p) {
            .object, .array => {},
            else => return error.InvalidMessage,
        };

        if (obj.get("id")) |id_val| {
            const id = RequestId.jsonParseFromValue(undefined, id_val, .{}) catch return error.InvalidMessage;
            return .{
                .request = .{
                    .id = id,
                    .method = method_val.string,
                    .params = params,
                },
            };
        }

        return .{
            .notification = .{
                .method = method_val.string,
                .params = params,
            },
        };
    }

    const id_val = obj.get("id") orelse return error.InvalidMessage;
    const id = RequestId.jsonParseFromValue(undefined, id_val, .{}) catch return error.InvalidMessage;

    const maybe_result = obj.get("result");
    const maybe_error = obj.get("error");
    // Per JSON-RPC 2.0 §5, a response MUST contain either `result` or `error`, never both or neither.
    if ((maybe_result != null) == (maybe_error != null)) {
        return error.InvalidMessage;
    }

    if (maybe_error) |err_val| {
        if (err_val != .object) return error.InvalidMessage;
        const code_val = err_val.object.get("code") orelse return error.InvalidMessage;
        if (code_val != .integer) return error.InvalidMessage;
        const msg_val = err_val.object.get("message") orelse return error.InvalidMessage;
        if (msg_val != .string) return error.InvalidMessage;
        return .{
            .response = .{
                .id = id,
                .payload = .{
                    .@"error" = .{
                        .code = code_val.integer,
                        .message = msg_val.string,
                        .data = err_val.object.get("data"),
                    },
                },
            },
        };
    }

    return .{
        .response = .{
            .id = id,
            .payload = .{ .result = maybe_result.? },
        },
    };
}

test "RequestId json parsing, stringify, and equality" {
    const allocator = std.testing.allocator;

    // Integer
    {
        const parsed = try std.json.parseFromSlice(RequestId, allocator, "42", .{});
        defer parsed.deinit();
        try std.testing.expect(RequestId.eql(.{ .integer = 42 }, parsed.value));
        const out = try json.stringifyAlloc(allocator, parsed.value, .{});
        defer allocator.free(out);
        try std.testing.expectEqualStrings("42", out);
    }

    // String
    {
        const parsed = try std.json.parseFromSlice(RequestId, allocator, "\"abc\"", .{});
        defer parsed.deinit();
        try std.testing.expect(RequestId.eql(.{ .string = "abc" }, parsed.value));
        try std.testing.expect(!RequestId.eql(.{ .string = "def" }, parsed.value));
        const out = try json.stringifyAlloc(allocator, parsed.value, .{});
        defer allocator.free(out);
        try std.testing.expectEqualStrings("\"abc\"", out);
    }

    // Null
    {
        const parsed = try std.json.parseFromSlice(RequestId, allocator, "null", .{});
        defer parsed.deinit();
        try std.testing.expect(RequestId.eql(.null, parsed.value));
        try std.testing.expect(!RequestId.eql(.{ .integer = 0 }, parsed.value));
        const out = try json.stringifyAlloc(allocator, parsed.value, .{});
        defer allocator.free(out);
        try std.testing.expectEqualStrings("null", out);
    }

    // Invalid token
    try std.testing.expectError(
        error.UnexpectedToken,
        std.json.parseFromSlice(RequestId, allocator, "true", .{}),
    );
}

test "JSON-RPC outgoing envelopes serialize per spec" {
    const allocator = std.testing.allocator;

    // Request with non-null optional params
    {
        const Params = struct { name: []const u8 };
        const req = Request([]const u8, ?Params){
            .id = .{ .integer = 1 },
            .method = "tools/call",
            .params = .{ .name = "echo" },
        };
        const out = try json.stringifyAlloc(allocator, req, .{});
        defer allocator.free(out);
        try std.testing.expectEqualStrings("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"echo\"}}", out);
    }

    // Notification with null optional params omits params
    {
        const notif = Notification([]const u8, ?struct {}){
            .method = "notifications/initialized",
            .params = null,
        };
        const out = try json.stringifyAlloc(allocator, notif, .{});
        defer allocator.free(out);
        try std.testing.expectEqualStrings("{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}", out);
    }

    // ResultResponse
    {
        const resp = ResultResponse(struct { ok: bool }){
            .id = .{ .string = "r-1" },
            .result = .{ .ok = true },
        };
        const out = try json.stringifyAlloc(allocator, resp, .{});
        defer allocator.free(out);
        try std.testing.expectEqualStrings("{\"jsonrpc\":\"2.0\",\"id\":\"r-1\",\"result\":{\"ok\":true}}", out);
    }

    // ErrorResponse omits null data
    {
        const err_resp = ErrorResponse{
            .id = .null,
            .@"error" = .{
                .code = ErrorCode.parse_error,
                .message = "Parse error",
            },
        };
        const out = try json.stringifyAlloc(allocator, err_resp, .{});
        defer allocator.free(out);
        try std.testing.expectEqualStrings("{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32700,\"message\":\"Parse error\"}}", out);
    }
}

test "parseIncomingMessage classifies response, error response, request, and notification" {
    const allocator = std.testing.allocator;

    // 1. Success response
    {
        const raw =
            \\{"jsonrpc":"2.0","id":7,"result":{"ok":true}}
        ;
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
        defer parsed.deinit();
        const msg = try parseIncomingMessage(parsed.value);
        try std.testing.expect(msg == .response);
        try std.testing.expect(msg.response.id.eql(.{ .integer = 7 }));
        try std.testing.expect(msg.response.payload == .result);
        try std.testing.expect(msg.response.payload.result.object.get("ok").?.bool);
    }

    // 2. Error response
    {
        const raw =
            \\{"jsonrpc":"2.0","id":"abc","error":{"code":-32601,"message":"Method not found","data":"extra"}}
        ;
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
        defer parsed.deinit();
        const msg = try parseIncomingMessage(parsed.value);
        try std.testing.expect(msg == .response);
        try std.testing.expect(msg.response.id.eql(.{ .string = "abc" }));
        try std.testing.expect(msg.response.payload == .@"error");
        try std.testing.expectEqual(ErrorCode.method_not_found, msg.response.payload.@"error".code);
        try std.testing.expectEqualStrings("Method not found", msg.response.payload.@"error".message);
        try std.testing.expectEqualStrings("extra", msg.response.payload.@"error".data.?.string);
    }

    // 3. Incoming request
    {
        const raw =
            \\{"jsonrpc":"2.0","id":1,"method":"ping"}
        ;
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
        defer parsed.deinit();
        const msg = try parseIncomingMessage(parsed.value);
        try std.testing.expect(msg == .request);
        try std.testing.expect(msg.request.id.eql(.{ .integer = 1 }));
        try std.testing.expectEqualStrings("ping", msg.request.method);
        try std.testing.expect(msg.request.params == null);
    }

    // 4. Incoming notification
    {
        const raw =
            \\{"jsonrpc":"2.0","method":"notifications/tools/list_changed","params":{}}
        ;
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
        defer parsed.deinit();
        const msg = try parseIncomingMessage(parsed.value);
        try std.testing.expect(msg == .notification);
        try std.testing.expectEqualStrings("notifications/tools/list_changed", msg.notification.method);
        try std.testing.expect(msg.notification.params != null);
    }
}

test "parseIncomingMessage validates jsonrpc version and envelope structure" {
    const allocator = std.testing.allocator;

    // Missing jsonrpc field
    {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, "{\"id\":1,\"method\":\"ping\"}", .{});
        defer parsed.deinit();
        try std.testing.expectError(error.InvalidJsonRpcVersion, parseIncomingMessage(parsed.value));
    }

    // Wrong jsonrpc version
    {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, "{\"jsonrpc\":\"1.0\",\"id\":1,\"method\":\"ping\"}", .{});
        defer parsed.deinit();
        try std.testing.expectError(error.InvalidJsonRpcVersion, parseIncomingMessage(parsed.value));
    }

    // Non-object root
    {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, "[1, 2, 3]", .{});
        defer parsed.deinit();
        try std.testing.expectError(error.InvalidMessage, parseIncomingMessage(parsed.value));
    }

    // Valid jsonrpc version but neither method nor result/error
    {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, "{\"jsonrpc\":\"2.0\",\"id\":1}", .{});
        defer parsed.deinit();
        try std.testing.expectError(error.InvalidMessage, parseIncomingMessage(parsed.value));
    }

    // Valid success response with `"result": null`
    {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, "{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":null}", .{});
        defer parsed.deinit();
        const msg = try parseIncomingMessage(parsed.value);
        try std.testing.expect(msg == .response);
        try std.testing.expect(msg.response.payload == .result);
        try std.testing.expect(msg.response.payload.result == .null);
    }

    // JSON-RPC 2.0 §5 mutual exclusivity: both result and error, or "error": null with result
    const invalid_messages = [_][]const u8{
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":1,\"error\":{\"code\":-1,\"message\":\"bad\"}}",
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":1,\"error\":null}",
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"error\":null}",
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"error\":\"not-an-object\"}",
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"error\":{\"message\":\"no code\"}}",
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"error\":{\"code\":\"str\",\"message\":\"bad code\"}}",
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"error\":{\"code\":-1}}",
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"error\":{\"code\":-1,\"message\":123}}",
        "{\"jsonrpc\":\"2.0\",\"id\":true,\"method\":\"ping\"}",
        "{\"jsonrpc\":\"2.0\",\"id\":[1],\"result\":true}",
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":123}",
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\",\"params\":42}",
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\",\"params\":null}",
        "{\"jsonrpc\":\"2.0\",\"method\":\"notify\",\"params\":\"bad\"}",
    };

    for (invalid_messages) |raw| {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
        defer parsed.deinit();
        try std.testing.expectError(error.InvalidMessage, parseIncomingMessage(parsed.value));
    }

    // RequestId.jsonParse rejects nested invalid container immediately without allocating a tree
    try std.testing.expectError(
        error.UnexpectedToken,
        std.json.parseFromSliceLeaky(RequestId, std.testing.failing_allocator, "{\"nested\":{\"deep\":1}}", .{}),
    );

    // RequestId.jsonParse rejects floats, scientific notation, and i64 overflow
    try std.testing.expectError(error.UnexpectedToken, std.json.parseFromSliceLeaky(RequestId, allocator, "1.5", .{}));
    try std.testing.expectError(error.UnexpectedToken, std.json.parseFromSliceLeaky(RequestId, allocator, "1e2", .{}));
    try std.testing.expectError(error.UnexpectedToken, std.json.parseFromSliceLeaky(RequestId, allocator, "9223372036854775808", .{}));

    // RequestId.jsonParse handles .allocated_number (allocate = .alloc_always) without leaking, and escaped strings
    {
        const parsed_num = try std.json.parseFromSlice(RequestId, allocator, "123456", .{ .allocate = .alloc_always });
        defer parsed_num.deinit();
        try std.testing.expect(RequestId.eql(.{ .integer = 123456 }, parsed_num.value));
    }
    {
        const parsed_str = try std.json.parseFromSlice(RequestId, allocator, "\"a\\\"b\\\\c\"", .{ .allocate = .alloc_always });
        defer parsed_str.deinit();
        try std.testing.expect(RequestId.eql(.{ .string = "a\"b\\c" }, parsed_str.value));
    }
}

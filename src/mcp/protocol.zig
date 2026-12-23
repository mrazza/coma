//! Model Context Protocol (MCP) wire types.

const std = @import("std");
const common = @import("common");

const Allocator = std.mem.Allocator;

/// Target MCP protocol version requested by COMA during `initialize`.
/// COMA requests `"2025-06-18"` (matching the baseline client features implemented here)
/// while also accepting `"2025-11-25"` in `supported_protocol_versions` for forward
/// compatibility with newer servers during version negotiation.
pub const latest_protocol_version = "2025-06-18";

/// MCP protocol versions supported by this client.
pub const supported_protocol_versions = [_][]const u8{
    "2024-11-05",
    "2025-03-26",
    "2025-06-18",
    "2025-11-25",
};

/// Returns true if `version` is a supported MCP protocol version.
pub fn isSupportedProtocolVersion(version: []const u8) bool {
    for (supported_protocol_versions) |supported| {
        if (std.mem.eql(u8, version, supported)) return true;
    }
    return false;
}

/// Metadata identifying an MCP client or server implementation.
pub const Implementation = struct {
    name: []const u8,
    version: []const u8,
    title: ?[]const u8 = null,

    pub fn jsonStringify(self: Implementation, jw: anytype) !void {
        try jw.beginObject();
        try common.json.stringifyFields(self, jw);
        try jw.endObject();
    }
};

/// Client capabilities sent during `initialize`.
pub const ClientCapabilities = struct {};

/// Parameters for MCP `initialize` request.
pub const InitializeParams = struct {
    protocolVersion: []const u8,
    capabilities: ClientCapabilities = .{},
    clientInfo: Implementation,
};

/// Result of MCP `initialize` request.
pub const InitializeResult = struct {
    protocolVersion: []const u8,
    capabilities: std.json.Value = .null,
    serverInfo: ?Implementation = null,
    instructions: ?[]const u8 = null,
};

/// Parameters for MCP `tools/list` request.
pub const ListToolsParams = struct {
    cursor: ?[]const u8 = null,

    pub fn jsonStringify(self: ListToolsParams, jw: anytype) !void {
        try jw.beginObject();
        try common.json.stringifyFields(self, jw);
        try jw.endObject();
    }
};

/// Definition of an MCP tool returned by `tools/list`.
pub const McpToolDef = struct {
    name: []const u8,
    title: ?[]const u8 = null,
    description: ?[]const u8 = null,
    inputSchema: std.json.Value = .{ .object = .empty },
};

/// Result of MCP `tools/list` request.
pub const ListToolsResult = struct {
    tools: []const McpToolDef = &.{},
    nextCursor: ?[]const u8 = null,
};

/// Parameters for MCP `tools/call` request.
pub const CallToolParams = struct {
    name: []const u8,
    arguments: ?std.json.Value = null,

    pub fn jsonStringify(self: CallToolParams, jw: anytype) !void {
        try jw.beginObject();
        try common.json.stringifyFields(self, jw);
        try jw.endObject();
    }
};

/// Embedded resource payload inside an MCP `resource` content block.
pub const EmbeddedResource = struct {
    uri: []const u8,
    mimeType: ?[]const u8 = null,
    text: ?[]const u8 = null,
    blob: ?[]const u8 = null,
};

const max_clone_depth: usize = 64;

/// Deep-clones a `std.json.Value` tree into `arena`, guarding against excessive nesting depth.
pub fn cloneJsonValue(arena: Allocator, val: std.json.Value) (Allocator.Error || error{NestingTooDeep})!std.json.Value {
    return cloneJsonValueDepth(arena, val, 0);
}

fn cloneJsonValueDepth(arena: Allocator, val: std.json.Value, depth: usize) (Allocator.Error || error{NestingTooDeep})!std.json.Value {
    if (depth > max_clone_depth) return error.NestingTooDeep;
    return switch (val) {
        .null, .bool, .integer, .float => val,
        .string => |s| .{ .string = try arena.dupe(u8, s) },
        .number_string => |s| .{ .number_string = try arena.dupe(u8, s) },
        .array => |arr| blk: {
            var cloned = try std.json.Array.initCapacity(arena, arr.items.len);
            for (arr.items) |item| {
                cloned.appendAssumeCapacity(try cloneJsonValueDepth(arena, item, depth + 1));
            }
            break :blk .{ .array = cloned };
        },
        .object => |obj| blk: {
            var cloned: std.json.ObjectMap = .empty;
            try cloned.ensureTotalCapacity(arena, obj.count());
            var it = obj.iterator();
            while (it.next()) |entry| {
                const key = try arena.dupe(u8, entry.key_ptr.*);
                const cloned_val = try cloneJsonValueDepth(arena, entry.value_ptr.*, depth + 1);
                cloned.putAssumeCapacityNoClobber(key, cloned_val);
            }
            break :blk .{ .object = cloned };
        },
    };
}

/// Content block returned inside an MCP `tools/call` result.
pub const ContentBlock = union(enum) {
    text: struct {
        text: []const u8,
    },
    image: struct {
        data: []const u8,
        mimeType: []const u8,
    },
    audio: struct {
        data: []const u8,
        mimeType: []const u8,
    },
    resource: struct {
        resource: EmbeddedResource,
    },
    resource_link: struct {
        uri: []const u8,
        name: ?[]const u8 = null,
        title: ?[]const u8 = null,
        description: ?[]const u8 = null,
        mimeType: ?[]const u8 = null,
    },
    unknown: std.json.Value,

    pub fn jsonParse(allocator: Allocator, source: anytype, options: std.json.ParseOptions) !ContentBlock {
        const json_value = try std.json.innerParse(std.json.Value, allocator, source, options);
        return jsonParseFromValue(allocator, json_value, options);
    }

    pub fn jsonParseFromValue(allocator: Allocator, source: std.json.Value, options: std.json.ParseOptions) !ContentBlock {
        if (source != .object) return error.UnexpectedToken;
        const alloc_always = options.allocate == .alloc_always;
        const type_val = source.object.get("type") orelse return .{
            .unknown = if (alloc_always) cloneJsonValue(allocator, source) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.NestingTooDeep => return error.UnexpectedToken,
            } else source,
        };
        if (type_val != .string) return error.UnexpectedToken;

        var variant_opts = options;
        variant_opts.ignore_unknown_fields = true;

        const kind = type_val.string;
        if (std.mem.eql(u8, kind, "text")) {
            const text_val = source.object.get("text") orelse return error.MissingField;
            if (text_val != .string) return error.UnexpectedToken;
            return .{ .text = .{
                .text = if (alloc_always) try allocator.dupe(u8, text_val.string) else text_val.string,
            } };
        } else if (std.mem.eql(u8, kind, "image")) {
            const data_val = source.object.get("data") orelse return error.MissingField;
            if (data_val != .string) return error.UnexpectedToken;
            const mime_val = source.object.get("mimeType") orelse return error.MissingField;
            if (mime_val != .string) return error.UnexpectedToken;
            return .{ .image = .{
                .data = if (alloc_always) try allocator.dupe(u8, data_val.string) else data_val.string,
                .mimeType = if (alloc_always) try allocator.dupe(u8, mime_val.string) else mime_val.string,
            } };
        } else if (std.mem.eql(u8, kind, "audio")) {
            const data_val = source.object.get("data") orelse return error.MissingField;
            if (data_val != .string) return error.UnexpectedToken;
            const mime_val = source.object.get("mimeType") orelse return error.MissingField;
            if (mime_val != .string) return error.UnexpectedToken;
            return .{ .audio = .{
                .data = if (alloc_always) try allocator.dupe(u8, data_val.string) else data_val.string,
                .mimeType = if (alloc_always) try allocator.dupe(u8, mime_val.string) else mime_val.string,
            } };
        } else if (std.mem.eql(u8, kind, "resource")) {
            const res_val = source.object.get("resource") orelse return error.MissingField;
            const resource = try std.json.innerParseFromValue(EmbeddedResource, allocator, res_val, variant_opts);
            return .{ .resource = .{ .resource = resource } };
        } else if (std.mem.eql(u8, kind, "resource_link")) {
            const uri_val = source.object.get("uri") orelse return error.MissingField;
            if (uri_val != .string) return error.UnexpectedToken;
            const name_val = if (source.object.get("name")) |v| switch (v) {
                .string => |s| if (alloc_always) try allocator.dupe(u8, s) else s,
                .null => null,
                else => return error.UnexpectedToken,
            } else null;
            const title_val = if (source.object.get("title")) |v| switch (v) {
                .string => |s| if (alloc_always) try allocator.dupe(u8, s) else s,
                .null => null,
                else => return error.UnexpectedToken,
            } else null;
            const desc_val = if (source.object.get("description")) |v| switch (v) {
                .string => |s| if (alloc_always) try allocator.dupe(u8, s) else s,
                .null => null,
                else => return error.UnexpectedToken,
            } else null;
            const mime_val = if (source.object.get("mimeType")) |v| switch (v) {
                .string => |s| if (alloc_always) try allocator.dupe(u8, s) else s,
                .null => null,
                else => return error.UnexpectedToken,
            } else null;
            return .{
                .resource_link = .{
                    .uri = if (alloc_always) try allocator.dupe(u8, uri_val.string) else uri_val.string,
                    .name = name_val,
                    .title = title_val,
                    .description = desc_val,
                    .mimeType = mime_val,
                },
            };
        } else {
            return .{
                .unknown = if (alloc_always) cloneJsonValue(allocator, source) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.NestingTooDeep => return error.UnexpectedToken,
                } else source,
            };
        }
    }
};

/// Result of MCP `tools/call` request.
pub const CallToolResult = struct {
    content: []const ContentBlock = &.{},
    structuredContent: ?std.json.Value = null,
    isError: ?bool = null,
};

test "isSupportedProtocolVersion" {
    try std.testing.expect(isSupportedProtocolVersion("2024-11-05"));
    try std.testing.expect(isSupportedProtocolVersion("2025-03-26"));
    try std.testing.expect(isSupportedProtocolVersion("2025-06-18"));
    try std.testing.expect(isSupportedProtocolVersion("2025-11-25"));
    try std.testing.expect(!isSupportedProtocolVersion("2020-01-01"));
    try std.testing.expect(!isSupportedProtocolVersion(""));
}

test "CallToolResult and ContentBlock parse known and unknown variants" {
    const allocator = std.testing.allocator;
    const json_str =
        \\{
        \\  "content": [
        \\    {"type": "text", "text": "hello", "annotations": {"audience": ["user"]}},
        \\    {"type": "image", "data": "AAEC", "mimeType": "image/png"},
        \\    {"type": "audio", "data": "AQID", "mimeType": "audio/wav"},
        \\    {"type": "resource", "resource": {"uri": "file:///a.txt", "mimeType": "text/plain", "text": "body"}},
        \\    {"type": "resource_link", "uri": "file:///b.txt", "name": "b.txt"},
        \\    {"type": "future_widget", "foo": 42}
        \\  ],
        \\  "structuredContent": {"count": 3},
        \\  "isError": false
        \\}
    ;

    const parsed = try std.json.parseFromSlice(CallToolResult, allocator, json_str, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();

    try std.testing.expectEqual(@as(usize, 6), parsed.value.content.len);
    try std.testing.expectEqualStrings("hello", parsed.value.content[0].text.text);
    try std.testing.expectEqualStrings("image/png", parsed.value.content[1].image.mimeType);
    try std.testing.expectEqualStrings("audio/wav", parsed.value.content[2].audio.mimeType);
    try std.testing.expectEqualStrings("file:///a.txt", parsed.value.content[3].resource.resource.uri);
    try std.testing.expectEqualStrings("body", parsed.value.content[3].resource.resource.text.?);
    try std.testing.expectEqualStrings("file:///b.txt", parsed.value.content[4].resource_link.uri);
    try std.testing.expectEqualStrings("b.txt", parsed.value.content[4].resource_link.name.?);
    try std.testing.expect(parsed.value.content[5] == .unknown);
    try std.testing.expectEqual(@as(i64, 3), parsed.value.structuredContent.?.object.get("count").?.integer);
    try std.testing.expectEqual(false, parsed.value.isError.?);
}

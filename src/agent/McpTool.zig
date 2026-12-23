//! Internal `agent.Tool` adapter backed by an MCP `Client` tool invocation.

const std = @import("std");
const llm = @import("llm");
const mcp = @import("mcp");
const Tool = @import("Tool.zig");
const ToolCallContext = @import("ToolCallContext.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const Client = mcp.Client;
const protocol = mcp.protocol;
const schema = mcp.schema;

const McpTool = @This();

tool: Tool,
client: *Client,
raw_name: []const u8,

const vtable: Tool.VTable = .{
    .execute = executeImpl,
    .deinit = null,
};

pub fn init(descriptor: llm.types.Tool, client: *Client, raw_name: []const u8) McpTool {
    return .{
        .tool = .{
            .descriptor = descriptor,
            .vtable = &vtable,
        },
        .client = client,
        .raw_name = raw_name,
    };
}

fn executeImpl(
    tool: *const Tool,
    allocator: Allocator,
    _: Io,
    _: ToolCallContext,
    args: []const llm.types.Argument,
) Tool.CallError![]const u8 {
    const self: *const McpTool = @fieldParentPtr("tool", tool);

    var temp_arena = std.heap.ArenaAllocator.init(allocator);
    defer temp_arena.deinit();

    const json_args = try schema.argumentsToJsonValue(temp_arena.allocator(), args);

    const call_res = self.client.callTool(temp_arena.allocator(), self.raw_name, json_args) catch |err| switch (err) {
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

    switch (call_res) {
        .rpc_error => |rpc_err| {
            return try std.fmt.allocPrint(
                allocator,
                "MCP JSON-RPC error ({d}) calling '{s}': {s}",
                .{ rpc_err.code, self.raw_name, rpc_err.message },
            );
        },
        .ok => |ok_res| {
            return try formatCallToolResult(allocator, ok_res);
        },
    }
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

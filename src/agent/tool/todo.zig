//! Agent tool for managing and injecting persistent TODO content into session context.

const std = @import("std");
const llm = @import("llm");
const agent = @import("../root.zig");
const SessionState = @import("../SessionState.zig");

/// `write_todo` tool for creating, updating, or clearing the persistent TODO list.
pub const Tool = agent.Tool.fromFn(.{
    .name = "write_todo",
    .description =
    \\Overwrite the entire TODO content.
    \\
    \\The content persists across conversation turns and compaction and
    \\is injected frequently into the context window. Use this for:
    \\  - Task tracking and progress updates
    \\  - Important notes and reminders
    \\
    \\Writing an empty string clears the entire todo list. Consider clearing
    \\the todo list when starting a new task.
    \\
    \\WARNING: This operation completely replaces the existing content.
    \\Always include all content you want to keep, not just the changes.
    ,
    .parameters = &.{
        .{
            .name = "content",
            .description = "The todo list in markdown format. To clear the todo list, pass an empty string.",
            .type = .string,
            .required = true,
        },
    },
}, execute);

/// Executes the tool call to set or clear the session's injected TODO context.
fn execute(allocator: std.mem.Allocator, ctx: agent.ToolCallContext, content: []const u8) ![]const u8 {
    if (content.len == 0) {
        ctx.clearInjectedContext();
        return try allocator.dupe(u8, "Todo list cleared.");
    } else {
        try ctx.setInjectedContext(content);
        return try allocator.dupe(u8, "Todo list updated.");
    }
}

test "Todo tool descriptor metadata" {
    try std.testing.expectEqualStrings("write_todo", Tool.descriptor.name);
    try std.testing.expectEqual(1, Tool.descriptor.parameters.len);
    try std.testing.expectEqualStrings("content", Tool.descriptor.parameters[0].name);
    try std.testing.expectEqual(llm.types.Tool.Param.Type.string, Tool.descriptor.parameters[0].type);
    try std.testing.expect(Tool.descriptor.parameters[0].required);
}

test "Todo tool update content" {
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    const args: []const llm.types.Argument = &.{
        .{
            .name = "content",
            .value = .{ .string = "- [ ] Write tests\n- [ ] Run tests" },
        },
    };

    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();

    const result = try Tool.execute(testing_allocator, arena.allocator(), io, &session_state, "call_1", args);

    try std.testing.expectEqualStrings("write_todo", result.tool_name);
    try std.testing.expectEqualStrings("call_1", result.id);
    try std.testing.expectEqualStrings("Todo list updated.", result.result);

    const injected = try session_state.getInjectedContext(testing_allocator, &Tool);
    defer if (injected) |ctx| testing_allocator.free(ctx);
    try std.testing.expect(injected != null);
    try std.testing.expectEqualStrings("- [ ] Write tests\n- [ ] Run tests", injected.?);
}

test "Todo tool clear content with empty string" {
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();

    // First update the todo list
    const update_args: []const llm.types.Argument = &.{
        .{
            .name = "content",
            .value = .{ .string = "- [ ] Task to clear" },
        },
    };
    _ = try Tool.execute(testing_allocator, arena.allocator(), io, &session_state, "call_1", update_args);

    const initial = (try session_state.getInjectedContext(testing_allocator, &Tool)).?;
    defer testing_allocator.free(initial);
    try std.testing.expectEqualStrings("- [ ] Task to clear", initial);

    // Now clear it
    const clear_args: []const llm.types.Argument = &.{
        .{
            .name = "content",
            .value = .{ .string = "" },
        },
    };
    const clear_res = try Tool.execute(testing_allocator, arena.allocator(), io, &session_state, "call_2", clear_args);

    try std.testing.expectEqualStrings("Todo list cleared.", clear_res.result);
    try std.testing.expectEqual(null, try session_state.getInjectedContext(testing_allocator, &Tool));
}

test "Todo tool overwrite existing content" {
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();
    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();

    const args1: []const llm.types.Argument = &.{
        .{
            .name = "content",
            .value = .{ .string = "Initial todo list" },
        },
    };
    _ = try Tool.execute(testing_allocator, arena.allocator(), io, &session_state, "call_1", args1);

    const initial = (try session_state.getInjectedContext(testing_allocator, &Tool)).?;
    defer testing_allocator.free(initial);
    try std.testing.expectEqualStrings("Initial todo list", initial);

    const args2: []const llm.types.Argument = &.{
        .{
            .name = "content",
            .value = .{ .string = "Overwritten todo list" },
        },
    };
    const res2 = try Tool.execute(testing_allocator, arena.allocator(), io, &session_state, "call_2", args2);

    try std.testing.expectEqualStrings("Todo list updated.", res2.result);
    const updated = (try session_state.getInjectedContext(testing_allocator, &Tool)).?;
    defer testing_allocator.free(updated);
    try std.testing.expectEqualStrings("Overwritten todo list", updated);
}

test "Todo tool missing required argument" {
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();
    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();

    const empty_args: []const llm.types.Argument = &.{};
    try std.testing.expectError(agent.Tool.CallError.RequiredArgumentMissing, Tool.execute(testing_allocator, arena.allocator(), io, &session_state, "call_1", empty_args));
}

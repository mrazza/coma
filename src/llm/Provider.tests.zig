const std = @import("std");
const llm = @import("llm");
const testing = @import("testing");

test "Provider.listModels delegates to VTable" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var mock_impl = testing.MockProvider{};
    const prov = mock_impl.provider();

    const result = try prov.listModels(arena.allocator());
    try std.testing.expectEqual(@as(usize, 0), result.models.len);
    try std.testing.expectEqual(@as(usize, 1), mock_impl.list_models_calls);
    try std.testing.expectEqual(arena.allocator(), mock_impl.last_arena.?);
}

test "Provider.executeStep delegates to VTable" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    var mock_impl = testing.MockProvider{ .allocator = allocator };
    defer mock_impl.deinit();
    const prov = mock_impl.provider();

    const model = llm.types.Model{
        .id = "test-model-id",
        .display_name = "Test Model",
    };
    const session_config = llm.types.SessionConfig{ .model = model };
    const input_steps = &[_]llm.types.Step{
        .{ .prompt = "hello" },
    };

    const last_step_continuation = testing.MockProvider.stepContinuation();

    const outcome = try prov.executeStep(arena.allocator(), session_config, input_steps, last_step_continuation);
    defer outcome.continuation.deinit();

    try std.testing.expectEqual(@as(usize, 1), mock_impl.execute_step_calls);
    try std.testing.expectEqual(arena.allocator(), mock_impl.last_arena.?);
    try std.testing.expectEqualStrings("test-model-id", mock_impl.last_session_config.?.model.id);
    try std.testing.expectEqualStrings("hello", mock_impl.last_input_steps.?[0].prompt);
    try std.testing.expectEqual(last_step_continuation, mock_impl.last_previous_step.?);
}

test "Provider.deinit delegates to VTable" {
    var mock_impl = testing.MockProvider{};
    const prov = mock_impl.provider();

    prov.deinit();
    try std.testing.expectEqual(@as(usize, 1), mock_impl.deinit_calls);
}

test "Provider.listModels returns custom success and error" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    // Test custom success
    {
        var mock_impl = testing.MockProvider{};
        const dummy_models = &[_]llm.types.Model{
            .{ .id = "custom-id", .display_name = "Custom Name" },
        };
        mock_impl.list_models_result = .{ .models = dummy_models };

        const prov = mock_impl.provider();
        const result = try prov.listModels(arena.allocator());

        try std.testing.expectEqual(@as(usize, 1), mock_impl.list_models_calls);
        try std.testing.expectEqualStrings("custom-id", result.models[0].id);
    }

    // Test custom error
    {
        var mock_impl = testing.MockProvider{};
        mock_impl.list_models_result = error.HttpRequestFailed;

        const prov = mock_impl.provider();
        try std.testing.expectError(error.HttpRequestFailed, prov.listModels(arena.allocator()));
    }
}

test "Provider.executeStep returns custom success and error" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const model = llm.types.Model{ .id = "id", .display_name = "name" };
    const session_config = llm.types.SessionConfig{ .model = model };

    // Test custom success
    {
        var mock_impl = testing.MockProvider{};
        const dummy_outputs = &[_]llm.types.ModelOutput{
            .{ .text = "custom-output" },
        };
        const step_continuation = testing.MockProvider.stepContinuation();
        const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
            .{ .result = .{ .model_output = dummy_outputs }, .continuation = step_continuation },
        };
        mock_impl.execute_step_results = &outcomes;

        const prov = mock_impl.provider();
        const outcome = try prov.executeStep(arena.allocator(), session_config, &.{}, null);
        defer outcome.continuation.deinit();

        try std.testing.expectEqual(@as(usize, 1), mock_impl.execute_step_calls);
        try std.testing.expectEqualStrings("custom-output", outcome.result.model_output[0].text);
    }

    // Test custom error
    {
        var mock_impl = testing.MockProvider{};
        const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
            error.HttpRequestFailed,
        };
        mock_impl.execute_step_results = &outcomes;

        const prov = mock_impl.provider();
        try std.testing.expectError(error.HttpRequestFailed, prov.executeStep(arena.allocator(), session_config, &.{}, null));
    }
}

test "Provider.executeStepStreaming delegates to VTable" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    var mock_impl = testing.MockProvider{ .allocator = allocator };
    defer mock_impl.deinit();
    const prov = mock_impl.provider();

    const model = llm.types.Model{
        .id = "test-model-id",
        .display_name = "Test Model",
    };
    const session_config = llm.types.SessionConfig{ .model = model };
    const input_steps = &[_]llm.types.Step{
        .{ .prompt = "hello" },
    };

    const prev_continuation = testing.MockProvider.stepContinuation();

    const CallbackState = struct {
        fn callback(ctx: ?*anyopaque, chunk: llm.types.StreamingChunk) void {
            _ = ctx;
            _ = chunk;
        }
    };

    const outcome = try prov.executeStepStreaming(arena.allocator(), session_config, input_steps, prev_continuation, CallbackState.callback, null);
    defer outcome.continuation.deinit();

    try std.testing.expectEqual(@as(usize, 1), mock_impl.execute_step_streaming_calls);
    try std.testing.expectEqual(@as(usize, 0), mock_impl.execute_step_calls);
    try std.testing.expectEqual(arena.allocator(), mock_impl.last_arena.?);
    try std.testing.expectEqualStrings("test-model-id", mock_impl.last_session_config.?.model.id);
    try std.testing.expectEqualStrings("hello", mock_impl.last_input_steps.?[0].prompt);
    try std.testing.expectEqual(prev_continuation, mock_impl.last_previous_step.?);
}

test "Provider.executeStepStreaming returns custom success and error" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const model = llm.types.Model{ .id = "id", .display_name = "name" };
    const session_config = llm.types.SessionConfig{ .model = model };

    const CallbackState = struct {
        fn callback(ctx: ?*anyopaque, chunk: llm.types.StreamingChunk) void {
            _ = ctx;
            _ = chunk;
        }
    };

    // Test custom success
    {
        var mock_impl = testing.MockProvider{};
        const dummy_outputs = &[_]llm.types.ModelOutput{
            .{ .text = "custom-output" },
        };
        const step_continuation = testing.MockProvider.stepContinuation();
        const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
            .{ .result = .{ .model_output = dummy_outputs }, .continuation = step_continuation },
        };
        mock_impl.execute_step_results = &outcomes;

        const prov = mock_impl.provider();
        const outcome = try prov.executeStepStreaming(arena.allocator(), session_config, &.{}, null, CallbackState.callback, null);
        defer outcome.continuation.deinit();

        try std.testing.expectEqual(@as(usize, 1), mock_impl.execute_step_streaming_calls);
        try std.testing.expectEqualStrings("custom-output", outcome.result.model_output[0].text);
    }

    // Test custom error
    {
        var mock_impl = testing.MockProvider{};
        const outcomes = [_](llm.Provider.ProviderError!llm.types.StepOutcome){
            error.HttpRequestFailed,
        };
        mock_impl.execute_step_results = &outcomes;

        const prov = mock_impl.provider();
        try std.testing.expectError(error.HttpRequestFailed, prov.executeStepStreaming(arena.allocator(), session_config, &.{}, null, CallbackState.callback, null));
    }
}

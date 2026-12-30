package agent_test

import (
	"context"
	"errors"
	"reflect"
	"testing"

	"github.com/ColeBurch/burrow/agent"
	"github.com/ColeBurch/burrow/ai"
	"github.com/ColeBurch/burrow/ai/providertest/openairesponses"
	"github.com/ColeBurch/burrow/ai/providertest/scriptedmodel"
)

func TestAgentPlaysScriptedModel(t *testing.T) {
	model, server := scriptedmodel.New(t,
		scriptedmodel.Turn{Text: "Reading both.", ToolCalls: []scriptedmodel.ToolCall{
			{Name: "read", Args: map[string]any{"path": "a.go", "limit": 3}},
			{Name: "read", Args: map[string]any{"path": "missing.go"}},
		}},
		scriptedmodel.Turn{ToolCalls: []scriptedmodel.ToolCall{
			{Name: "read", Args: map[string]any{"path": "b <&>\n\"c\".go"}},
		}},
		scriptedmodel.Turn{Text: "All read."},
	)
	sequential := agent.ToolExecutionModeSequential
	var got []any
	read := agent.AgentTool[any, any]{
		Tool:              ai.Tool{Name: "read", Description: "Read a file", Parameters: map[string]any{"type": "object"}},
		ToolExecutionMode: &sequential,
		Execute: func(_ context.Context, _ string, params any, _ agent.AgentToolUpdateCallback[any]) (agent.AgentToolResult[any], error) {
			got = append(got, params)
			path := params.(map[string]any)["path"].(string)
			if path == "missing.go" {
				return agent.AgentToolResult[any]{}, errors.New("no such file")
			}
			return agent.AgentToolResult[any]{Content: []ai.ToolResultContent{
				ai.TextContent{Type: ai.ContentTypeText, Text: "contents of " + path},
			}}, nil
		},
	}
	a := agent.NewAgent(&agent.AgentOptions{
		InitialState: &agent.InitialAgentState{Model: &model, Tools: []agent.AgentTool[any, any]{read}},
		ResolveAuth:  scriptedmodel.Auth,
	})

	if err := a.PromptText(t.Context(), "Read the files."); err != nil {
		t.Fatal(err)
	}

	wantArgs := []any{
		map[string]any{"path": "a.go", "limit": float64(3)},
		map[string]any{"path": "missing.go"},
		map[string]any{"path": "b <&>\n\"c\".go"},
	}
	if !reflect.DeepEqual(got, wantArgs) {
		t.Errorf("tool arguments = %#v, want %#v", got, wantArgs)
	}
	state := a.State()
	var roles []string
	for _, message := range state.Messages {
		roles = append(roles, message.AgentMessageType())
	}
	wantRoles := []string{"user", "assistant", "toolResult", "toolResult", "assistant", "toolResult", "assistant"}
	if state.ErrorMessage != "" || !reflect.DeepEqual(roles, wantRoles) {
		t.Fatalf("error = %q, roles = %q, want %q", state.ErrorMessage, roles, wantRoles)
	}
	for i, want := range map[int]string{1: "Reading both.", 6: "All read."} {
		content := state.Messages[i].(ai.AssistantMessage).Content
		if text, ok := content[0].(ai.TextContent); !ok || text.Text != want {
			t.Errorf("message %d content = %#v, want text %q first", i, content, want)
		}
	}

	// The last request carries each tool result under the ID of its own call.
	requests := server.Requests()
	if len(requests) != 3 {
		t.Fatalf("got %d requests, want 3", len(requests))
	}
	outputs := map[any]any{}
	for _, item := range openairesponses.InputItems(t, requests[2], "function_call_output") {
		outputs[item["call_id"]] = item["output"]
	}
	wantOutputs := map[any]any{
		"call_1": "contents of a.go",
		"call_2": "no such file",
		"call_3": "contents of b <&>\n\"c\".go",
	}
	if !reflect.DeepEqual(outputs, wantOutputs) {
		t.Errorf("tool outputs sent to the model = %#v, want %#v", outputs, wantOutputs)
	}
}

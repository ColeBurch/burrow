package baseAgent_test

import (
	"context"
	"reflect"
	"testing"

	"github.com/ColeBurch/burrow/agent"
	"github.com/ColeBurch/burrow/ai"
	"github.com/ColeBurch/burrow/ai/providertest/openairesponses"
	"github.com/ColeBurch/burrow/ai/providertest/scriptedmodel"
	"github.com/ColeBurch/burrow/baseAgent"
)

func TestCreateAgentSessionPlaysScriptedModel(t *testing.T) {
	model, server := scriptedmodel.New(t,
		scriptedmodel.Turn{ToolCalls: []scriptedmodel.ToolCall{
			{Name: "read", Args: map[string]any{"path": "a.go"}},
		}},
		scriptedmodel.Turn{Text: "All read."},
	)
	read := agent.AgentTool[any, any]{
		Tool: ai.Tool{Name: "read", Description: "Read a file", Parameters: map[string]any{"type": "object"}},
		Execute: func(_ context.Context, _ string, params any, _ agent.AgentToolUpdateCallback[any]) (agent.AgentToolResult[any], error) {
			return agent.AgentToolResult[any]{Content: []ai.ToolResultContent{
				ai.TextContent{Type: ai.ContentTypeText, Text: "contents of " + params.(map[string]any)["path"].(string)},
			}}, nil
		},
	}
	result, err := baseAgent.CreateAgentSession(t.Context(), baseAgent.CreateAgentSessionOptions{
		Model:       model,
		Credentials: scriptedmodel.Credentials(t, model),
		Tools:       []agent.AgentTool[any, any]{read},
	})
	if err != nil {
		t.Fatal(err)
	}

	if err := result.Session.Prompt(t.Context(), "Read a.go.", nil); err != nil {
		t.Fatal(err)
	}

	messages := result.Session.SessionManager.BuildSessionContext().Messages
	var roles []string
	for _, message := range messages {
		roles = append(roles, message.AgentMessageType())
	}
	if want := []string{"user", "assistant", "toolResult", "assistant"}; !reflect.DeepEqual(roles, want) {
		t.Fatalf("session roles = %q, want %q; messages = %#v", roles, want, messages)
	}
	last := messages[3].(ai.AssistantMessage)
	if len(last.Content) != 1 || last.Content[0].(ai.TextContent).Text != "All read." {
		t.Errorf("final reply = %#v, want All read.", last)
	}
	outputs := openairesponses.InputItems(t, server.Requests()[1], "function_call_output")
	if len(outputs) != 1 || outputs[0]["output"] != "contents of a.go" {
		t.Errorf("tool results sent to the model = %#v, want the contents of a.go", outputs)
	}
}

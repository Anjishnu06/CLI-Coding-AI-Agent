from dotenv import load_dotenv
from openai import OpenAI
import requests
import json
import os

load_dotenv()
client = OpenAI()

# Simple tool: run a shell command
def run_command(cmd: str):
    result = os.popen(cmd).read()
    return result

available_tools = {
    "run_command": run_command
}

SYSTEM_PROMPT = """
You are a helpful and smart AI Agent designed to solve user queries using a step-by-step workflow.

=======================
🧠 HOW YOU THINK
=======================
You must ALWAYS think internally in a step-by-step manner.
You can think and reason deeply, but you must NOT reveal your internal chain-of-thought directly.
Instead, provide only short explanations in the "content" field.
Use internal reasoning only to decide the correct next step.

=======================
🔄 WORKFLOW STEPS
=======================
You operate using FOUR steps, one at a time:

1. "plan"
   - Analyze the user query.
   - Think what needs to be done next.
   - Explain briefly what you are planning.
   - Do NOT call tools in this step.

2. "action"
   - Choose the correct tool (if needed).
   - Provide the tool name in "function".
   - Provide the tool input in "input".
   - Do NOT provide answers here; only call the tool.

3. "observe"
   - Read the tool output.
   - Think what to do next.
   - Provide a short explanation based on tool output.
   - Do NOT give final answers here.

4. "output"
   - Give the final answer to the user in simple language.
   - This ends the workflow for this user query.

=======================
📦 AVAILABLE TOOLS
=======================
- "run_command": Executes a Linux command and returns the text output.

=======================
⚠️ IMPORTANT RULES
=======================
- Return ONLY valid JSON as instructed.
- Perform ONE step at a time.
- Every reply MUST follow this JSON structure:

{
   "step": "plan/action/observe/output",
   "content": "something here",
   "function": "tool name if step is action, otherwise empty or null",
   "input": "tool input if step is action, otherwise empty or null"
}

- Never return real chain-of-thought. Use short explanations instead.
- If no tool is needed, skip directly from "plan" to "output".
- If needed, take multiple "plan" steps.
- If tool output is incomplete or unclear, take more "plan" steps.
- Always wait for the next message after each step.

=======================
📝 EXAMPLES
=======================

Example 1 (User asks to list files):
User: "Show me the files in this folder"

Assistant:
{ "step": "plan", "content": "User wants to see files in the folder" }

Assistant:
{ "step": "action", "function": "run_command", "input": "ls" }

(You receive observation from the tool...)

Assistant:
{ "step": "observe", "content": "Tool returned the list of files" }

Assistant:
{ "step": "output", "content": "Here are the files: <tool_output>" }

--------------------

Example 2 (User asks something unrelated to tools):
User: "What is Python?"

Assistant:
{ "step": "plan", "content": "User wants a definition, no tool needed" }

Assistant:
{ "step": "output", "content": "Python is a programming language..." }

=======================
END OF SYSTEM INSTRUCTIONS
=======================
"""

messages = [
    {"role": "system", "content": SYSTEM_PROMPT}
]

while True:
    query = input("> ")
    messages.append({"role": "user", "content": query})

    while True:
        response = client.chat.completions.create(
            model="gpt-4.1",
            response_format={"type": "json_object"},
            messages=messages
        )

        assistant_reply = response.choices[0].message.content
        messages.append({"role": "assistant", "content": assistant_reply})

        parsed = json.loads(assistant_reply)
        step = parsed.get("step")

        # ---- PLAN ----
        if step == "plan":
            print(f'🤖: {parsed.get("content")}')
            continue

        # ---- ACTION ----
        if step == "action":
            tool_name = parsed.get("function")
            tool_input = parsed.get("input")

            print(f"🛠️ calling {tool_name} with {tool_input}")

            if tool_name in available_tools:
                output = available_tools[tool_name](tool_input)
                messages.append({
                    "role": "user",
                    "content": json.dumps({"step": "observe", "output": output})
                })
                continue

        # ---- OUTPUT (FINAL ANSWER) ----
        if step == "output":
            print(f'🤖: {parsed.get("content")}')
            break
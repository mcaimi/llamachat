#!/usr/bin/env python
#
# Functions that helps handling responses from AI agents
#

import json


def _table_cell(value) -> str:
    """Make a value safe to be rendered inside a single Markdown table cell."""
    return " ".join(str(value).split()).replace("|", "\\|")


def dict_to_markdown_table(data):
    """
    Convert a dictionary of key-value pairs into a Markdown-formatted table.

    Args:
        data (dict): Dictionary with keys as column headers and values as rows.

    Returns:
        str: Markdown-formatted table string.
    """

    # Get the keys (column headers) from the input dictionary
    headers = [_table_cell(k) for k in data.keys()]
    values = [_table_cell(v) for v in data.values()]

    # Initialize the Markdown table string
    markdown_table = f"| {'|'.join(headers)} |\n"  # Header row
    markdown_table += f"| {'---|' * len(headers)} \n"  # Separator row

    # Iterate over each key-value pair in the dictionary
    row = f"| {'|'.join(values)} |\n"
    markdown_table += row

    # done (blank line keeps consecutive tables separated)
    return markdown_table + "\n"


def format_mcp_response(mcp_call):
    info = f"| Field | Value |\n| ---|--- |\n"
    info += f"| **Tool** | `{mcp_call.name}` |\n"
    info += f"| **Server** | `{mcp_call.server_label}` |\n"
    info += f"| **ID** | `{mcp_call.id}` |\n"
    info += f"| **Arguments** | `{_table_cell(mcp_call.arguments)}` |\n"
    if mcp_call.error:
        info += f"| **Error** | `{_table_cell(mcp_call.error)}` |\n"
    info += "\n"

    output_data = None
    if mcp_call.output:
        try:
            parsed = json.loads(mcp_call.output)
            output_data = {"label": mcp_call.name, "content": json.dumps(parsed, indent=2)}
        except json.JSONDecodeError:
            output_data = {"label": mcp_call.name, "content": mcp_call.output}

    return info, output_data


def format_mcp_list_tools(mcp_list_tools):
    """
    Print MCP list tools in a nicely formatted way.

    Args:
        mcp_list_tools (object): MCP server object containing server_label, id,
            and a list of tool objects.
    """

    # preformat call stack
    tool_list_response = dict_to_markdown_table(
        {
            "MCP Server": mcp_list_tools.server_label,
            "ID": mcp_list_tools.id,
            "Available Tools": len(mcp_list_tools.tools)
        }
    )

    # Iterate over each tool in the MCP server's list of tools
    for i, tool in enumerate(mcp_list_tools.tools, 1):
        tool_parameters: str = ""
        # Parse and display the input schema of the current tool
        if tool.input_schema:
            properties = tool.input_schema.get('properties', {})

            # iterate over parameters
            for param_name, param_info in properties.items():
                param_type = param_info.get('type', 'unknown')
                param_desc = param_info.get('description', 'No description')

                tool_parameters += f"     • {param_name} ({param_type})"
                if param_desc:
                    tool_parameters += f"       {param_desc}"

        # format tool list
        tool_list_response += dict_to_markdown_table(
            {
                f"Tool {i}": tool.name,
                f"Tool {i} Description": tool.description or "",
                f"Tool {i} Parameters": tool_parameters,
            }
        )

    # return list
    return tool_list_response


def format_usage(response) -> str:
    usage = response.usage
    return dict_to_markdown_table(
        {
            "ID": response.id,
            "Model": response.model,
            "Timestamp": response.created_at,
            "Status": response.status,
            "Input Tokens": f":violet-badge[{usage.input_tokens if usage else '-'}]",
            "Output Tokens": f":orange-badge[{usage.output_tokens if usage else '-'}]",
            "Total Tokens": f":grey-badge[{usage.total_tokens if usage else '-'}]",
        }
    )


def format_output_item(item) -> (str, dict | None):
    """
    Format a non-message output item (tool calls, tool listings, reasoning)
    for the inference stack panel.

    Returns:
        (str, dict | None): Markdown description of the item and an optional
            tool output entry ({"label": ..., "content": ...}).
    """
    info = ""
    tool_output = None

    match item.type:
        case "mcp_call":
            info, tool_output = format_mcp_response(item)
        case "mcp_list_tools":
            info = format_mcp_list_tools(item)
        case "file_search_call":
            info += f"| Field | Value |\n| ---|--- |\n"
            info += f"| **Type** | `file_search` |\n"
            info += f"| **ID** | `{item.id}` |\n"
            info += f"| **Status** | `{item.status}` |\n"
            info += f"| **Queries** | `{_table_cell(', '.join(item.queries))}` |\n\n"
            if item.results:
                tool_output = {"label": f"file_search:{item.id}", "content": str(item.results)}
        case "web_search_call":
            info += f"| Field | Value |\n| ---|--- |\n"
            info += f"| **Type** | `web_search` |\n"
            info += f"| **ID** | `{item.id}` |\n"
            info += f"| **Status** | `{item.status}` |\n\n"
            if item.action:
                tool_output = {"label": f"web_search:{item.id}", "content": str(item.action)}
        case "reasoning":
            parts = [s.text for s in (item.summary or []) if getattr(s, "text", None)]
            parts += [c.text for c in (item.content or []) if getattr(c, "text", None)]
            info += f"| Field | Value |\n| ---|--- |\n"
            info += f"| **Type** | `reasoning` |\n"
            info += f"| **ID** | `{item.id}` |\n\n"
            if parts:
                tool_output = {"label": f"reasoning:{item.id}", "content": "\n\n".join(parts)}
        case _:
            info += f"| Field | Value |\n| ---|--- |\n"
            info += f"| **Type** | `{item.type}` |\n"
            info += f"| **ID** | `{getattr(item, 'id', '-')}` |\n\n"

    return info, tool_output


def format_response(response) -> (str, str, list):
    output_response = ""
    tool_outputs = []

    tool_call_response = format_usage(response)

    for output_item in response.output:
        if output_item.type == "message":
            for content in output_item.content or []:
                match content.type:
                    case "output_text":
                        output_response += f"{content.text}"
                    case "refusal":
                        output_response += f"{content.refusal}"
        else:
            info, tool_output = format_output_item(output_item)
            tool_call_response += info
            if tool_output:
                tool_outputs.append(tool_output)

    return output_response, tool_call_response, tool_outputs


def format_streaming_response(response) -> (str, str, dict | None):
    streaming_text_fragment = ""
    response_callstack = ""
    tool_output = None

    match (response.type):
        case "response.output_text.delta":
            streaming_text_fragment = f"{response.delta}"
        case "response.output_item.done":
            if response.item.type != "message":
                response_callstack, tool_output = format_output_item(response.item)
        case "response.completed":
            response_callstack = format_usage(response.response)
        case _:
            pass

    return streaming_text_fragment, response_callstack, tool_output



# Flag to track if we've warned about missing language_tool
_warned_no_java = False
language_tool = None


def get_language_tool():
    global language_tool, _warned_no_java
    if language_tool is None:
        try:
            import language_tool_python
            language_tool = language_tool_python.LanguageTool('en-US', config={"maxCheckThreads": 1, "maxSpellingSuggestions": 1})
        except (ModuleNotFoundError, Exception) as e:
            if not _warned_no_java:
                print(f"Warning: language_tool_python not available ({e}). Grammar check will be skipped.")
                _warned_no_java = True
            return None
    return language_tool


def grammar_check(text):
    text = text.strip()

    if text == "":
        return False
    
    tool = get_language_tool()
    if tool is None:
        # Fallback: if no language tool available, assume grammar is OK
        return True
    
    matches = tool.check(text)
    return len(matches) == 0
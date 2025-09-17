from langchain_community.tools import WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.tools import Tool
from datetime import datetime

from langchain_community.tools import WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.tools import Tool
from datetime import datetime

def save_to_txt(data: dict, filename: str = "research_output.txt"):
    """
    Saves structured research data to a text file with proper formatting.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Start the formatted text block
    formatted_text = f"---- Research Output -----\n"
    formatted_text += f"Timestamp: {timestamp}\n\n"

    # Iterate through the dictionary items and format each line
    for key, value in data.items():
        # Handle lists and other types differently for better readability
        if isinstance(value, list):
            formatted_text += f"{key.capitalize()}: {', '.join(value)}\n"
        else:
            formatted_text += f"{key.capitalize()}: {value}\n"
    
    formatted_text += "\n"

    try:
        with open(filename, "a", encoding="utf-8") as f:
            f.write(formatted_text)
        return f"Data successfully saved to {filename}"
    except Exception as e:
        return f"Error saving file: {e}"

# Save tool
save_tool = Tool(
    name="save_text_to_file",
    func=save_to_txt,
    description="Saves structured research data to a text file"
)

# Search tool
search = DuckDuckGoSearchRun()
search_tool = Tool(
    name="search",
    func=search.run,
    description="Search the web for information"
)

# Wikipedia tool
api_wrapper = WikipediaAPIWrapper(
    top_k_results=1,
    doc_content_chars_max=1500  # increased for more context
)
wiki = WikipediaQueryRun(api_wrapper=api_wrapper)
wiki_tool = Tool(
    name="wikipedia",
    func=wiki.run,
    description="Search Wikipedia for detailed information"
)

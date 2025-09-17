from dotenv import load_dotenv
from pydantic import BaseModel
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor

from tools import search_tool, wiki_tool, save_tool,save_to_txt

load_dotenv()


class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]


# Load Gemini API key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

llm_gemini = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=GEMINI_API_KEY
)

# Pydantic parser
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

# Prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a research assistant that will help generate a research paper.
Answer the user query in brief and use necessary tools.

You MUST use the provided tools (`search`, `wikipedia`) to gather information.
Do not answer directly without calling at least one tool.
If the user asks to save the data to a file, you must include 'save_text_to_file' in the 'tools_used' list of your output.

Wrap the output in this format and provide no other text:
{format_instructions}
""",
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())

# Define tools
tools = [search_tool, wiki_tool, save_tool]

agent = create_tool_calling_agent(
    llm=llm_gemini,
    prompt=prompt,
    tools=tools
)

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

print("Loaded tools:", [tool.name for tool in tools])

# Get user query
query = input("Hi there researcher!!\nHow can I help you today? :\n ")

# Run agent
raw_response = agent_executor.invoke({"query": query})

try:
    structured_response = parser.parse(raw_response["output"])
    print("\nFinal Structured Response:\n", structured_response)
    if "save_text_to_file" in structured_response.tools_used:
        print("\nSaving the structured data to file...")
        save_result = save_to_txt(structured_response.dict())
        print(save_result)
except Exception as e:
    print("Error parsing response:", e)
    print("Raw Response - ", raw_response)

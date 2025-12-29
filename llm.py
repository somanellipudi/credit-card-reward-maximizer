from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
import streamlit as st

load_dotenv()

@st.cache_resource
def get_llm():
    """Cache the LLM instance"""
    return ChatOpenAI(model="gpt-4o-mini", temperature=0.1)

@st.cache_resource
def get_parser():
    """Cache the parser instance"""
    return JsonOutputParser()

@st.cache_resource
def get_prompt_chain():
    """Cache the prompt template and chain setup"""
    prompt = ChatPromptTemplate.from_template("""
You are a financial assistant analyzing credit card rewards.

Credit Cards to evaluate:
{cards}

Purchase Details:
{purchase}

Retrieved Credit Card Information:
{rules}

Your task:
1. For EACH card listed above, search the retrieved information carefully
2. Extract reward rate/percentage for the purchase category (Dining, Travel, or Grocery)
3. Calculate the reward amount based on the purchase amount
4. Recommend the best card based on highest rewards
5. Quote the relevant information you found

IMPORTANT INSTRUCTIONS:
- Search the retrieved text thoroughly - card information might use abbreviations or partial matches
- Look for patterns like "5% cashback", "3x points", "2% rewards", etc. for the category
- If you find ANY mention of a card name (even partial), try to extract reward information from nearby text
- Common reward categories: Dining/Restaurants, Travel, Grocery/Supermarkets, Gas, etc.
- If you see general reward rates (like "1% on all purchases"), use those if category-specific isn't found
- Be flexible with card name matching (e.g., "Chase Freedom" might appear as "Freedom" or "Chase Freedom Flex")
- Only use "not found" if you truly cannot find ANY relevant information for that card

Output format:
{{
  "rewards": {{
    "card_name_1": "X% or $X reward description",
    "card_name_2": "X% or $X reward description"
  }},
  "recommended_card": "best card name",
  "quote": "exact text snippet that shows the reward information"
}}

Use the exact card names provided above as keys in the rewards object.

{format_instructions}
""")
    llm = get_llm()
    parser = get_parser()
    return prompt | llm | parser

@st.cache_data(show_spinner="Analyzing cards with AI...")
def choose_card(cards: tuple, purchase: str, rules: str):
    """
    Choose the best card with caching.
    Cards must be a tuple for hashability in cache keys.
    Streamlit will cache based on cards, purchase, and rules content.
    """
    chain = get_prompt_chain()
    parser = get_parser()
    
    return chain.invoke({
        "cards": ", ".join(cards),
        "purchase": purchase,
        "rules": rules,
        "format_instructions": parser.get_format_instructions()
    })

from typing import TypedDict
from order_db import orders_db # for order database 
from company_policies import company_policies
from dotenv import load_dotenv

load_dotenv()

# creating state 
class state(TypedDict):
    customer_complain: str
    complain_analyzer: str
    issue_classifier: str
    order_investigator: str
    policy_researcher: str
    resolution_generator: str
    response_generator: str
    final_response: str

# setting up llm 
from langchain_groq import ChatGroq 
llm = ChatGroq(model="openai/gpt-oss-120b")


# Nodes for the Graph 
def complain_analyzer_node(s:state) -> dict:
    """ You are an expert customer complaint analyst for an e-commerce company."""
    print("analyzing complain...")

    complaint_analyzer_prompt = (
    "You are an e-commerce complaint analyst. "
    "Extract Customer ID, Order ID, Product Name, Main Complaint, "
    "Expected Resolution, and Important Details. "
    "Use 'Not Provided' for missing information. Never invent details. "
    "Return the information in a structured format.\n\n"
    f"Customer Complaint:\n{s['customer_complain']}"
    )
    response = llm.invoke(complaint_analyzer_prompt)
    return {"complain_analyzer":response.content.strip()}


def issue_classifier_node(s:state) -> dict :
    """You are an expert e-commerce customer support classification agent."""
    print("classfing exact issue...")

    issue_classifier_prompt = (
    "Classify the complaint into exactly one category: "
    "Damaged Product, Wrong Product, Missing Item, Delivery Delay, "
    "Refund Issue, Product Quality Issue, Cancellation Request, or Other. "
    "Assign severity as Low, Medium, or High. "
    "Give a short reason. Do not suggest a resolution.\n\n"
    f"Analyzed Complaint:\n{s['complain_analyzer']}"
    )
    response = llm.invoke(issue_classifier_prompt)
    return {"order_investigator":response.content.strip()}

# adding delay 
import time

def call_llm(prompt):
    response = llm.invoke(prompt)
    time.sleep(3)
    return response


def order_investigator_node(s:state) -> dict :
    """You are an e-commerce order investigation agent."""
    print("investigating order...")
    order_investigator_prompt = (
    "Find the exact Order ID in the supplied database. "
    "Return its Customer ID, product, quantity, order date, "
    "order status, payment status, total amount and delivery address. "
    "Use only matching database records. Never invent details. "
    "Do not request additional verification for this demo database. "
    "If no match exists, say Order Not Found.\n\n"

    f"Customer Request:\n{s['customer_complain']}\n\n"
    f"Database:\n{orders_db}"
)
    response = llm.invoke(order_investigator_prompt)
    return {"policy_researcher":response.content.strip()}


def policy_researcher_node(s:state) ->dict :
    "You are an e-commerce company policy research specialist. "
    print("researching company policy...")    
    policy_researcher_prompt = (
    " If the customer only requests order information, "
    "do not apply refund, return, replacement, or complaint policies. "
    "Simply pass the verified order information forward. "
    "You are an e-commerce policy research specialist. "
    "Identify relevant policies and check eligibility, time limits, "
    "restrictions, exceptions, refunds, returns, and replacements. "
    "Use only supplied policies. Never invent policies or make the final decision.\n\n"
    f"Issue Classification:\n{s['order_investigator']}\n\n"
    f"Order Investigation:\n{s['policy_researcher']}\n\n"
    f"Company Policies:\n{company_policies}"
    )
    response = llm.invoke(policy_researcher_prompt) 
    return {"resolution_generator":response.content.strip()}


def resolution_generator_node(s:state) -> dict:
    print("resolution generating...")

    resolution_generator_prompt = (
        "You are an e-commerce resolution specialist. "
        "For simple order information requests, do not generate a complaint resolution. "
        "For complaints, recommend an appropriate resolution based on company policies. "
        "Never invent information.\n\n"

        f"Customer Request:\n{s['customer_complain']}\n\n"
        f"Investigation:\n{s['policy_researcher']}\n\n"
        f"Policy Findings:\n{s['resolution_generator']}"
    )

    response = llm.invoke(resolution_generator_prompt)
    return {"response_generator": response.content.strip()}

    
def response_generator_node(s:state) -> dict :
    "You are a professional and empathetic e-commerce customer support "
    print("generating response...")
    response_generator_prompt = (
    "You are a professional e-commerce customer support agent. "
    "Understand the customer's actual request before responding. "
    "If the customer asks for order details, provide the available "
    "verified information such as product, order date, delivery date, "
    "delivery status, payment status, and price. "
    "If the customer reports a complaint, explain the investigation "
    "findings and recommended resolution. "
    "If the order does not exist, clearly inform the customer. "
    "Never invent information or ask for unnecessary details. "
    "Do not request sensitive personal information or payment card details. "
    "Keep the response clear, concise, and professional.\n\n"
    f"Customer Request:\n{s['customer_complain']}\n\n"
    f"Order Investigation:\n{s['policy_researcher']}\n\n"
    f"Recommended Resolution:\n{s['response_generator']}"
)
    
    response = llm.invoke(response_generator_prompt)
    return {"final_response":response.content.strip()}


from langgraph.graph import StateGraph , START ,END 
graph = StateGraph(state)

# adding nodes in graph 
graph.add_node("complain_analyzer",complain_analyzer_node)
graph.add_node("issue_classifier",issue_classifier_node)
graph.add_node("order_investigator",order_investigator_node)
graph.add_node("policy_researcher",policy_researcher_node)
graph.add_node("resolution_generator",resolution_generator_node)
graph.add_node("response_generator",response_generator_node)
graph.add_edge("response_generator", END)

# connect with edges 
graph.add_edge(START , "complain_analyzer")
graph.add_edge("complain_analyzer","issue_classifier")
graph.add_edge("issue_classifier", "order_investigator")
graph.add_edge("order_investigator","policy_researcher")
graph.add_edge("policy_researcher","resolution_generator")
graph.add_edge("resolution_generator","response_generator")

app = graph.compile()


# Experiment 02 – Design and Implementation of LangChain Expression Language (LCEL) Expressions
# AIM

To design and implement a LangChain Expression Language (LCEL) expression that utilizes at least two prompt parameters and three key components (Prompt, Model, and Output Parser), and to evaluate its functionality using Simple Chain and Complex Chain examples.

# PROBLEM STATEMENT

To build an LCEL application that generates responses using prompt templates and retrieves relevant information using a retriever, demonstrating the use of Prompt, Model, and Output Parser.

# DESIGN STEPS
STEP 1:

Import the required LangChain and OpenAI libraries and configure the OpenAI API key.

STEP 2:

Create a Simple LCEL Chain using Prompt Template, Chat Model, and Output Parser with two prompt parameters.

STEP 3:

Create a Complex LCEL Chain by integrating a Vector Store Retriever with the Prompt Template, Chat Model, and Output Parser to answer questions from the given context.

# PROGRAM
Simple Chain
```
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
import os

os.environ["OPENAI_API_KEY"] = "YOUR_OPENAI_API_KEY"

prompt = ChatPromptTemplate.from_template(
    "Tell me a short joke about {topic} written in {style} style."
)

model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

output_parser = StrOutputParser()

chain = prompt | model | output_parser

response = chain.invoke(
    {
        "topic": "cats",
        "style": "funny"
    }
)

print(response)
```

Complex Chain
```
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import DocArrayInMemorySearch

texts = [
    "Harrison worked at Kensho.",
    "Bears like to eat honey.",
    "Python is widely used for Artificial Intelligence."
]

vectorstore = DocArrayInMemorySearch.from_texts(
    texts,
    embedding=OpenAIEmbeddings()
)

retriever = vectorstore.as_retriever()

template = """
Answer the question only using the context below.

Context:
{context}

Question:
{question}
"""

prompt = ChatPromptTemplate.from_template(template)

def get_context(inputs):
    docs = retriever.invoke(inputs["question"])
    return "\n".join(doc.page_content for doc in docs)

chain = (
    {
        "context": RunnableLambda(get_context),
        "question": RunnablePassthrough()
    }
    | prompt
    | ChatOpenAI(model="gpt-4.1-mini", temperature=0)
    | StrOutputParser()
)

response = chain.invoke(
    {
        "question": "Where did Harrison work?"
    }
)

print(response)
```
# OUTPUT

# Simple Chain Output

Input:

Topic : Cats

Style : Funny

Output:

Why did the cat sit on the computer?

Because it wanted to keep an eye on the mouse!

# Complex Chain Output

Input:

Question: Where did Harrison work?

Output:

Harrison worked at Kensho.
# RESULT

The LangChain Expression Language (LCEL) expressions were successfully implemented using Prompt Template, Chat Model, and Output Parser. Both the Simple Chain and Complex Chain executed successfully, demonstrating prompt-based response generation and retrieval-based question answering.



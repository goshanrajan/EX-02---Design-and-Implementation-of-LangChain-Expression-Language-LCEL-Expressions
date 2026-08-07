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
import os
import openai

from dotenv import load_dotenv, find_dotenv

# Load API key from .env file
_ = load_dotenv(find_dotenv())
openai.api_key = os.environ['OPENAI_API_KEY']

# LangChain imports
from langchain.prompts import ChatPromptTemplate
from langchain.chat_models import ChatOpenAI
from langchain.schema.output_parser import StrOutputParser


# STEP 1: Create the prompt
prompt = ChatPromptTemplate.from_template(
    "Tell me a short joke about {topic} written in {style} style."
)


# STEP 2: Create the language model
model = ChatOpenAI(
    temperature=0
)


# STEP 3: Create the output parser
output_parser = StrOutputParser()


# STEP 4: Create the LCEL chain
chain = prompt | model | output_parser


# STEP 5: Provide input values
response = chain.invoke(
    {
        "topic": "cats",
        "style": "funny"
    }
)


# STEP 6: Display the output
print("Simple Chain Output")
print(response)
```

Complex Chain
```
import os
import openai

from dotenv import load_dotenv, find_dotenv

# Load API key from .env file
_ = load_dotenv(find_dotenv())
openai.api_key = os.environ['OPENAI_API_KEY']


# LangChain imports
from langchain.prompts import ChatPromptTemplate
from langchain.chat_models import ChatOpenAI
from langchain.schema.output_parser import StrOutputParser

from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import DocArrayInMemorySearch


# STEP 1: Create the documents
texts = [
    "Harrison worked at Kensho.",
    "Bears like to eat honey.",
    "Python is widely used for Artificial Intelligence."
]


# STEP 2: Create embeddings and vector store
vectorstore = DocArrayInMemorySearch.from_texts(
    texts,
    embedding=OpenAIEmbeddings()
)


# STEP 3: Create retriever
retriever = vectorstore.as_retriever()


# STEP 4: Create the prompt
template = """
Answer the question only using the context below.

Context:
{context}

Question:
{question}
"""

prompt = ChatPromptTemplate.from_template(template)


# STEP 5: Function to retrieve relevant context
def get_context(inputs):
    docs = retriever.get_relevant_documents(
        inputs["question"]
    )
    
    return "\n".join(
        doc.page_content for doc in docs
    )


# STEP 6: Create the LCEL chain
from langchain.schema.runnable import RunnableLambda, RunnablePassthrough

chain = (
    {
        "context": RunnableLambda(get_context),
        "question": RunnablePassthrough()
    }
    | prompt
    | ChatOpenAI(temperature=0)
    | StrOutputParser()
)


# STEP 7: Ask a question
response = chain.invoke(
    {
        "question": "Where did Harrison work?"
    }
)


# STEP 8: Display the result
print("Complex Chain Output")
print(response)
```
# OUTPUT

# Simple Chain Output

<img width="682" height="135" alt="image" src="https://github.com/user-attachments/assets/35d0903e-e99a-43ea-a316-9fc75d56925b" />



# Complex Chain Output

<img width="430" height="80" alt="image" src="https://github.com/user-attachments/assets/b8e8b6e5-d3f3-4008-bf4d-f889914820f2" />

# RESULT

The LangChain Expression Language (LCEL) expressions were successfully implemented using Prompt Template, Chat Model, and Output Parser. Both the Simple Chain and Complex Chain executed successfully, demonstrating prompt-based response generation and retrieval-based question answering.



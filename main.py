from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama  

def main():
    info = '''
        Deep learning algorithms are typically trained on large datasets of labeled data. The algorithms learn to associate features in the data with the correct labels. For example, in an image recognition task, the algorithm might learn to associate certain features in an image (such as the shape of an object or the color of an object) with the correct label (such as "dog" or "cat").
        Once a deep learning algorithm has been trained, it can accurately classify new data based on the patterns it learned.
        Deep learning works by using artificial neural networks to learn from data. Neural networks are made up of layers of interconnected nodes, and each node is responsible for learning a specific feature of the data. Building on our previous example with images – in an image recognition network, the first layer of nodes might learn to identify edges, the second layer might learn to identify shapes, and the third layer might learn to identify objects.
        As the network learns, the weights on the connections between the nodes are adjusted so that the network can better classify the data. These adjustments are made based on the network's performance on the training data, often through techniques like backpropagation. This process is called training, and it can be done using a variety of techniques, such as supervised learning, unsupervised learning, and reinforcement learning.
        Deep Learning data taken from https://cloud.google.com/discover/what-is-deep-learning
    '''

    summary_template = f'''
        Given the information: {info}, i want you to create:
        1. a summary of the information
        2. two interesting facts about the information
    '''

    summary_prompt_template = PromptTemplate(
        input_variables=["info"],
        template=summary_template,
    )

    llm = ChatOllama(model="llama3.2:1b")
    chain = summary_prompt_template | llm
    response = chain.invoke({"info": info})
    print(response.content)


if __name__ == "__main__":
    main()

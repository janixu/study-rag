from sentence_transformers import SentenceTransformer
import chromadb
import dashscope

def qwen_answer(question, context):
    """调用通义千问API生成答案"""
    # 构建提示词
    prompt = f"""基于以下信息回答问题：

{context}

问题：{question}

答案："""

    # 调用通义API
    dashscope.api_key = "你的通义API密钥" # 需替换为自己的KEY
    response = dashscope.Generation.call(
        model='qwen-turbo',
        messages=[{'role': 'user', 'content': prompt}],
        result_format='message'
    )

    # 返回答案
    if response.status_code == 200:
        return response.output.choices[0].message.content
    else:
        return f"请求失败: {response.code} - {response.message}"

def vectorize_and_store(chunks, model):
    """将文本块向量化并存入ChromaDB"""
    # 初始化ChromaDB（内存模式）
    client = chromadb.Client()
    collection = client.create_collection("knowledge_base")

    # 生成所有文本块的向量
    embeddings = model.encode(chunks).tolist()

    # 生成所有文本块的唯一ID
    ids = [f"chunk_{j}" for j in range(len(chunks))]

    # 添加到数据库
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids
    )

    print("向量化完成，并存入ChromaDB")
    return collection

def main():
    # 读取文本
    with open("knowledge.txt", 'r', encoding='utf-8') as f:
        content = f.read()
    print(f"文本长度: {len(content)}")

    # 分割文本
    chunks = [chunk.strip() for chunk in content.split('\n') if chunk.strip()]
    print(f"分割块数: {len(chunks)}")

    # 向量化并存储
    model = SentenceTransformer('BAAI/bge-small-zh-v1.5')
    collection = vectorize_and_store(chunks, model)

    # 输入问题
    question = input("\n请输入问题：")
    query_vec = model.encode(question)
    results = collection.query(query_embeddings=query_vec, n_results=3)

    # 调用通义API生成答案
    if results['documents']:
        print("\n找到相关内容：")
        for i, doc in enumerate(results['documents'][0]):
            print(f"  {i+1}. {doc[:100]}")

        print("\n正在生成答案...")
        context = "\n".join(results['documents'][0])
        answer = qwen_answer(question, context)
        print(f"\n{answer}")
    else:
        print("\n未找到相关内容")

if __name__ == "__main__":
    main()

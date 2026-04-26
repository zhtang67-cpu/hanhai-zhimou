from zhipuai import ZhipuAI

# 你的API KEY
client = ZhipuAI(api_key="3b78db3c88da4d639c5b84488b17b78f.SdtOuXZMKUY6sF9m")

try:
    print("正在测试智谱GLM API连通性...")
    response = client.chat.completions.create(
        model="glm-4",
        messages=[{"role": "user", "content": "你好，测试API连通性"}],
        max_tokens=20
    )
    print("✅ API激活成功！返回结果：")
    print(response.choices[0].message.content)
except Exception as e:
    print("❌ API激活失败，错误原因：")
    print(str(e))
import os
import json
from loguru import logger
from zhipuai import ZhipuAI


class GeoQAService:
    def __init__(self):
        # 1. 加载专业地学知识库
        self.kb_path = os.path.join(os.path.dirname(__file__), "knowledge_base.json")
        with open(self.kb_path, "r", encoding="utf-8") as f:
            self.knowledge_base = json.load(f)
        logger.info("✅ 瀚海智眸·专业地学知识库加载完成")

        # 2. 初始化智谱API，启动时自动测试连通性
        self.use_api = False
        self.client = None
        try:
            self.client = ZhipuAI(api_key="3b78db3c88da4d639c5b84488b17b78f.SdtOuXZMKUY6sF9m")
            # 启动时先测试API是否能正常调用
            self._test_api_connection()
            self.use_api = True
            logger.info("✅ 智谱GLM API初始化成功，连接正常")
        except Exception as e:
            self.use_api = False
            logger.warning(f"⚠️ API初始化失败，自动切换为纯知识库精准回答：{str(e)}")

    # API连通性测试（核心，用来判断API是否激活成功）
    def _test_api_connection(self):
        test_response = self.client.chat.completions.create(
            model="glm-4",
            messages=[{"role": "user", "content": "你好，测试连通性"}],
            max_tokens=10
        )
        if not test_response.choices:
            raise Exception("API返回内容异常")
        return True

    # 修复：精准关键词匹配，不再单字乱匹配
    def _retrieve_knowledge(self, question):
        all_items = []
        for category in self.knowledge_base.values():
            all_items.extend(category)

        matched = []
        # 项目核心关键词库，只匹配核心名词，彻底避免单字乱命中
        core_keyword_lib = [
            "BiJiaNet", "IoU", "MIoU", "Swin Transformer", "CBAM", "UperNet", "CNN",
            "筏式养殖", "高分卫星", "非法养殖", "系统功能", "创新点", "目标用户",
            "海水养殖", "养殖区分类"
        ]
        for item in all_items:
            standard_question = item["question"]
            # 提取标准问题的核心关键词
            item_keywords = [kw for kw in core_keyword_lib if kw in standard_question]
            # 只有用户问题包含核心关键词，才命中匹配
            if item_keywords and all(kw in question for kw in item_keywords[:2]):
                matched.append(item)
        return matched[:1]  # 只返回最匹配的1条，避免冲突

    # 最终回答逻辑
    def answer(self, question):
        # 特殊问题预设，彻底解决「你是谁」乱答
        if "你是谁" in question or "你叫什么" in question:
            return {
                "question": question,
                "answer": "我是瀚海智眸的地学知识问答助手，专为近海养殖遥感解译场景打造，基于项目专业知识库为您解答问题。",
                "matched_knowledge": [],
                "source": "系统预设"
            }

        # 第一步：检索专业知识库
        matched = self._retrieve_knowledge(question)
        if matched:
            standard_ans = matched[0]["answer"]
            # 有正常API就润色，无API直接输出标准答案
            if self.use_api:
                try:
                    prompt = f"请基于以下专业答案，用简洁正式的语言回答，不添加额外信息、不编造内容：{standard_ans}"
                    response = self.client.chat.completions.create(
                        model="glm-4",
                        messages=[{"role": "user", "content": prompt}]
                    )
                    final_ans = response.choices[0].message.content
                except:
                    final_ans = standard_ans
            else:
                final_ans = standard_ans
            source = "项目专业知识库"
        else:
            final_ans = "抱歉，该问题超出瀚海智眸·近海养殖地学知识库范围。"
            source = "超出范围"

        return {
            "question": question,
            "answer": final_ans,
            "matched_knowledge": matched,
            "source": source
        }


qa_service = GeoQAService()
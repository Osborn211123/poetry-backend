import torch
from datetime import datetime
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from model_utils import PoetryModel, getData, opt

try:
    from pypinyin import pinyin, Style
except ImportError:
    pass

# 获取汉字韵母
def get_rhyme(char):
    try:
        res = pinyin(char, style=Style.NORMAL)[0][0]
        return res[-2:] if len(res) >= 2 else res
    except:
        return ""

# 藏头诗生成核心逻辑
def generate_poem(model, start_str, id2word, word2id, prefix):
    result = []
    start_len = len(start_str)
    pre_char = "[START]"
    idx = 0
    cur_len = 0
    target_rhyme = None

    # 初始输入
    input_tensor = torch.tensor([[word2id["[START]"]]], dtype=torch.long).to(opt.device)
    hidden = None

    # 加载风格前缀语句
    for char in prefix:
        if char not in word2id:
            continue
        _, hidden = model(input_tensor, hidden)
        input_tensor = torch.tensor([[word2id[char]]], dtype=torch.long).to(opt.device)

    # 循环生成诗句
    for _ in range(opt.max_gen_len):
        output, hidden = model(input_tensor, hidden)
        prob = torch.softmax(output[0] / opt.temperature, dim=-1)
        select_idx = torch.multinomial(prob, 1).item()
        current_char = id2word[select_idx]

        # 押韵逻辑
        if opt.use_rhyme and target_rhyme and pre_char == "，":
            for _ in range(5):
                select_idx = torch.multinomial(prob, 1).item()
                current_char = id2word[select_idx]
                if get_rhyme(current_char) == target_rhyme:
                    break

        # 藏头分句逻辑
        if pre_char in ("，", "。", "！", "[START]") or cur_len >= opt.sentence_len:
            if idx >= start_len:
                break
            current_char = start_str[idx]
            idx += 1
            cur_len = 0
            if opt.use_rhyme and idx % 2 == 0:
                target_rhyme = get_rhyme(current_char)
            if current_char not in word2id:
                result.append(f"[{current_char}]")
                input_tensor = torch.tensor([[word2id["，"]]], dtype=torch.long).to(opt.device)
                pre_char = "，"
                continue

        else:
            cur_len += 1

        result.append(current_char)
        pre_char = current_char
        input_tensor = torch.tensor([[word2id[current_char]]], dtype=torch.long).to(opt.device)

    return "".join(result)

# 保存生成记录到文件
def save_record(content, acrostic, style):
    if not opt.save_poem:
        return
    time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    text = f"{'='*30}\n时间：{time_str}\n藏头：{acrostic}\n风格：{style}\n内容：\n{content}\n{'='*30}\n\n"
    with open(opt.save_path, "a", encoding="utf-8") as f:
        f.write(text)

# 加载词典与模型
_, word2id, id2word = getData("poetry.npz")
model = torch.load("poetry_model.pth", map_location=opt.device)
model.eval()

# 初始化接口服务
app = FastAPI()
# 全局跨域配置，允许前端访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 接口入参模型
class ReqData(BaseModel):
    start_words: str
    style: str
    temperature: float
    use_rhyme: bool

# 生成诗词接口
@app.post("/generate_poem")
def api_generate(req: ReqData):
    opt.style = req.style
    opt.start_words = req.start_words
    opt.temperature = req.temperature
    opt.use_rhyme = req.use_rhyme

    prefix = opt.prefix_words
    raw_poem = generate_poem(model, req.start_words, id2word, word2id, prefix)
    format_poem = raw_poem.replace("，", "，\n").replace("。", "。\n")
    save_record(format_poem, req.start_words, req.style)

    return {
        "code": 200,
        "style": req.style,
        "acrostic": req.start_words,
        "poem": format_poem
    }

# 获取风格列表接口
@app.get("/get_style_list")
def api_style():
    return {
        "code": 200,
        "styles": list(opt.prefix_map.keys())
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=10000)
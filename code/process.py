# process.py

import pandas as pd
from sklearn.model_selection import train_test_split
from tokenizer import JiebaTokenizer
import config


def process():
    print("开始处理数据")

    # 1. 读取数据
    df = pd.read_csv(config.RAW_DATA_DIR / 'online_shopping_10_cats.csv',
                     usecols=['review', 'label'], encoding='utf-8')

    # 2. 过滤数据
    df = df.dropna()
    df = df[df['review'].str.strip().ne('')]

    # 3. 划分数据集
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    # 4. 构建词表
    JiebaTokenizer.build_vocab(train_df['review'].tolist(),
                               config.PROCESSED_DATA_DIR / 'vocab.txt')

    # 5. 构建 Tokenizer 对象
    tokenizer = JiebaTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'vocab.txt')

    # 6. 构建训练集并保存
    train_df['review'] = train_df['review'].apply(
        lambda x: tokenizer.encode(x, seq_len=config.SEQ_LEN))
    train_df.to_json(config.PROCESSED_DATA_DIR / 'indexed_train.jsonl',
                     orient='records', lines=True)

    # 7. 构建测试集并保存
    test_df['review'] = test_df['review'].apply(
        lambda x: tokenizer.encode(x, seq_len=config.SEQ_LEN))
    test_df.to_json(config.PROCESSED_DATA_DIR / 'indexed_test.jsonl',
                    orient='records', lines=True)

    print("数据处理完成")


if __name__ == '__main__':
    process()

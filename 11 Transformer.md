# Transformer

## RNN的困境

面对同一个机器翻译任务：

- RNN的做法：

  ![image-20261216093258904](./assets/image-20261216093258904.png)

  RNN的困境在于：

  1. 特征表达问题：比如说Computer这个单词的翻译对于Vision这个单词的翻译没有作用
  2. 训练效率问题：Computer与Vision这两个单词不能同时训练，这里具有一个同步关系

- Transformer的做法：

  ![image-20261216093719445](./assets/image-20261216093719445.png)

  Transformer同时解决了RNN的存在的问题

  1. 更高效地实现 **注意力机制**
  2. 解决训练时的并行问题



## Transformer网络结构

![Transformer Architecture](./assets/Transformer Architecture.svg)

### 基础概念

#### Token

> **Token（词元）是文本经过分词处理后，模型所处理的基本单位。**
>
> Token 可以是一个完整的单词、单词的一部分、一个汉字，也可以是标点符号。

1.  **什么是 Token？**

   - Transformer 无法直接处理自然语言文本，因此需要先通过 **Tokenizer（分词器）** 将文本拆分成一个个 Token。

     - 例如，向模型输入：

       ```
       I am a student
       ```

       经过 **分词器** 后，一种可能的分词结果：

       ```
       ["I", "am", "a", "student"]
       ```

       这里一共有 4 个 Token。

   - 但是，**Token 不一定等于单词**。

     - 例如，不同文本可能有如下分词结果：

       | 原始文本       | 可能的 Token 划分      | Token 数量 |
       | -------------- | ---------------------- | ---------- |
       | I am a student | `I` `am` `a` `student` | 4          |
       | unbelievable   | `un` `believ` `able`   | 3          |
       | Hello!         | `Hello` `!`            | 2          |
       | 我是学生       | `我` `是` `学生`       | 3          |
       | 人工智能       | `人工` `智能`          | 2          |

       具体如何划分，由模型使用的 Tokenizer 决定，上述仅为示意。

2. **Token 与 One-Hot 编码的关系**

   - 假设我们有一个词汇表，我需要把模型输入转换为特征向量

     | Token   | Token ID | One-Hot 编码       |
     | ------- | -------- | ------------------ |
     | I       | 0        | [1, 0, 0, 0, 0, 0] |
     | am      | 1        | [0, 1, 0, 0, 0, 0] |
     | a       | 2        | [0, 0, 1, 0, 0, 0] |
     | student | 3        | [0, 0, 0, 1, 0, 0] |
     | teacher | 4        | [0, 0, 0, 0, 1, 0] |
     | .       | 5        | [0, 0, 0, 0, 0, 1] |

   - 输入文本经过以下转换：

     ```
     原始文本 "I am a student"
             ↓
     Tokenizer（分词器）
             ↓
     Token 序列 ["I", "am", "a", "student"]
             ↓
     Token ID 序列 [0, 1, 2, 3]
             ↓
     One-Hot 编码
     ```

   - 最终得到 One-Hot 矩阵：
     \[
     X= \begin{bmatrix} 1&0&0&0&0&0\\ 0&1&0&0&0&0\\ 0&0&1&0&0&0\\ 0&0&0&1&0&0 \end{bmatrix}_{4\times6}
     \]
     其中：

     - 行数 \(4\)：输入序列的 Token 数量。
     - 列数 \(6\)：词汇表中的 Token 总数量。



#### 模型维度

> **模型维度（Model Dimension）**，用 \(d_{\text{model}}\) 表示，是指 Transformer 主干网络中，**用于表示每个 Token 的特征向量的维度（长度）**。

- **什么是模型维度？**

  举个例子：

  - 假设向模型输入：

    ```
    I am a student
    ```

    经过分词器（Tokenizer）处理后：

    ```
    ["I", "am", "a", "student"]
    ```

    此时有 4 个 Token。

  - 由于神经网络只能处理数值，因此需要通过**嵌入层（Embedding）**将每个 Token 转换为一个数值向量。

  - 假设设置模型维度：
    $$
    d_{\text{model}}=3
    $$
    那么，每个 Token 就使用一个 3 维的向量来表示：

    | Token   | 特征向量        |
    | ------- | --------------- |
    | I       | [0.2, 0.5, 0.1] |
    | am      | [0.3, 0.1, 0.7] |
    | a       | [0.4, 0.2, 0.1] |
    | student | [0.9, 0.2, 0.3] |

    将这些向量组合成一个矩阵：
    $$
    E= \underbrace{ \begin{bmatrix} 0.2&0.5&0.1\\ 0.3&0.1&0.7\\ 0.4&0.2&0.1\\ 0.9&0.2&0.3 \end{bmatrix} }_{4\times3}
    $$
    其中：

    - **行数（4）：** Token 数量，即序列长度 \(n\)。
    - **列数（3）：** 每个 Token 的特征向量维度，即模型维度 \(d_{\text{model}}\)。

- **模型维度由谁决定？**

  > 模型维度是设计模型时人为设置的**超参数（Hyperparameter）**。

  例如：

  | 模型维度                  | 含义                           |
  | ------------------------- | ------------------------------ |
  | \(d_{\text{model}}=128\)  | 使用 128 个数值表示一个 Token  |
  | \(d_{\text{model}}=512\)  | 使用 512 个数值表示一个 Token  |
  | \(d_{\text{model}}=1024\) | 使用 1024 个数值表示一个 Token |

  原始 Transformer Base 模型采用 \(d_{\text{model}}=512\)。

  通常，模型维度越大，潜在的特征表达能力越强，但参数量和计算开销也越大。



### Transformer基本组成

![image-20261216095258410](./assets/image-20261216095258410.png)

- Transformer的 **Encoder** 与 **Decoder** 都是这样的堆叠的形式

  那么既然要堆叠，也就是说编码器与解码器输出的向量的维度是固定的

- 为什么需要堆叠？

  > 参考**堆叠多个隐藏层**的思想：**通过多层非线性变换，提高模型的表达能力和复杂特征提取能力。**

  - **对于Encoder来说**：增强编码器的**特征提取能力**和非线性表达能力，逐层提取更加复杂、抽象的语义特征，使模型能够更好地理解输入序列。
  - **对于Decoder来说**：增强解码器的**非线性表达能力**和序列生成能力，逐层融合已生成序列的上下文信息与 Encoder 提供的语义信息，使模型能够更加准确地预测下一个 Token。



## Transformer的数据流

- 输入（法语）：`Je suis étudiant`

  输出（英语）：`I am a student`

- 假设Transformer的输入与输出都采用**One-Hot 编码**。

  - Encoder 词汇表（法语）

    | Token    | ID   | One-Hot 编码 |
    | -------- | ---- | ------------ |
    | Je       | 0    | [1, 0, 0]    |
    | suis     | 1    | [0, 1, 0]    |
    | étudiant | 2    | [0, 0, 1]    |

  - Decoder 词汇表（英语）

    | Token   | ID   | One-Hot 编码       |
    | ------- | ---- | ------------------ |
    | <BOS>   | 0    | [1, 0, 0, 0, 0, 0] |
    | I       | 1    | [0, 1, 0, 0, 0, 0] |
    | am      | 2    | [0, 0, 1, 0, 0, 0] |
    | a       | 3    | [0, 0, 0, 1, 0, 0] |
    | student | 4    | [0, 0, 0, 0, 1, 0] |
    | <EOS>   | 5    | [0, 0, 0, 0, 0, 1] |

    其中：

    - `<BOS>`：Begin of Sequence，序列开始标志。
    - `<EOS>`：End of Sequence，序列结束标志。

### Transformer的输入

#### 原始输入Inputs

<img src="./assets/image-20261216130119128.png" alt="image-20261216130119128" style="zoom:33%;" />

原始输入使用 One-HOT编码，得到 \[ X= \begin{bmatrix} 1&0&0\\ 0&1&0\\ 0&0&1 \end{bmatrix}_{3\times3} \]

其中：

- 行数表示输入序列长度
- 列数表示源语言词汇表大小

#### 嵌入层

<img src="./assets/image-20261216130133975.png" alt="image-20261216130133975" style="zoom:33%;" />
$$
\underbrace{X}_{\substack{\text{One-Hot 输入矩阵}\\3\times3}}
\xrightarrow{\text{Input Embedding}}
\underbrace{E}_{\substack{\text{嵌入特征矩阵}\\3\times4}}
$$

- **为什么需要嵌入层？**

  - 这是因为One-Hot编码的向量至少有三个问题：

    - 无法直接体现语义关系

    - 维度过高
    - 向量过于稀疏

    为了便于理解，我们使用一个例子说明：

  - 假设词汇表中有 6 个 Token：

    | Token         | One-Hot 编码       |
    | ------------- | ------------------ |
    | cat（猫）     | [1, 0, 0, 0, 0, 0] |
    | dog（狗）     | [0, 1, 0, 0, 0, 0] |
    | tiger（老虎） | [0, 0, 1, 0, 0, 0] |
    | car（汽车）   | [0, 0, 0, 1, 0, 0] |
    | bus（公交车） | [0, 0, 0, 0, 1, 0] |
    | train（火车） | [0, 0, 0, 0, 0, 1] |

    - **无法直接体现语义关系**

      从语义上来说：

      - cat 和 dog 比较相似，都属于动物。
      - cat 和 car 差异较大，一个是动物，一个是交通工具。

      但是计算它们的欧氏距离是像等的：
      \[
      \begin{aligned} d(\text{cat},\text{dog})&=\sqrt{(1-0)^2+(0-1)^2}=\sqrt{2}\\ d(\text{cat},\text{car})&=\sqrt{(1-0)^2+(0-1)^2}=\sqrt{2} \end{aligned}
      \]
      实际上，任意两个不同 Token 的 One-Hot 向量之间的欧氏距离都是 \(\sqrt{2}\)。

      那么也就是说：

      > **One-Hot 只能区分不同的 Token，无法直接表示 Token 之间的语义相似性。**

    - **维度过高**

      假设词汇表大小为 $V=50000$

      那么每个 Token 都需要使用一个 50000 维的 One-Hot 向量表示。

      如果直接将其作为 Transformer 主干网络的特征表示，将带来很大的计算和存储开销。

    - **向量过于稀疏**

      我们还是假设词汇表大小为 $V=50000$

      那么一个 50000 维的 One-Hot 向量中，只有一个元素为 1，其余 49999 个元素均为 0，即比表示为：
      $$
      x=[0,0,\cdots,1,\cdots,0,0]
      $$
      这种向量称为**稀疏向量（Sparse Vector）**。

      它只携带 Token 的身份信息，没有直接提供丰富的特征信息。

- **主要目的**：通过一个变换将 **单词的one-hot表示** 转换为 **能够学习语义特征的连续向量表示（维度与 模型维度$d_{model}$ 一致）**。

- **举个例子**

  - **原始输入矩阵**

    假设输入序列为 `Je suis étudiant`，经过 One-Hot 编码得到：
    \[
    X= \begin{bmatrix} 1&0&0\\ 0&1&0\\ 0&0&1 \end{bmatrix}_{3\times3}
    \]

  - **嵌入权重矩阵**

    假设模型维度 \(d_{\text{model}}=4\)，则嵌入层需要将每个 Token 从 3 维的 One-Hot 向量映射为 4 维的特征向量。

    定义嵌入权重矩阵 \(W_E\)：
    \[
    W_E= \begin{bmatrix} 0.2&0.5&0.1&0.8\\ 0.3&0.1&0.7&0.4\\ 0.9&0.2&0.3&0.6 \end{bmatrix}_{3\times4}
    \]
    其中：

    - 行数表示源语言词汇表大小。
    - 列数表示模型维度 \(d_{\text{model}}\)。
    - 矩阵中的所有元素均为可学习的**模型权重参数**，此处为假设数值。

  - **嵌入层的计算过程**

    通过矩阵乘法完成映射：
    \[
    \begin{aligned} E&=XW_E\\ &=\begin{bmatrix} 1&0&0\\ 0&1&0\\ 0&0&1 \end{bmatrix}_{3\times3} \begin{bmatrix} 0.2&0.5&0.1&0.8\\ 0.3&0.1&0.7&0.4\\ 0.9&0.2&0.3&0.6 \end{bmatrix}_{3\times4}\\ &=\begin{bmatrix} 0.2&0.5&0.1&0.8\\ 0.3&0.1&0.7&0.4\\ 0.9&0.2&0.3&0.6 \end{bmatrix}_{3\times4} \end{aligned}
    \]
    得到每个 Token 的嵌入向量：

    | Token    | One-Hot 向量 | Embedding 向量       |
    | -------- | ------------ | -------------------- |
    | Je       | [1, 0, 0]    | [0.2, 0.5, 0.1, 0.8] |
    | suis     | [0, 1, 0]    | [0.3, 0.1, 0.7, 0.4] |
    | étudiant | [0, 0, 1]    | [0.9, 0.2, 0.3, 0.6] |

    可以发现，One-Hot 向量与嵌入权重矩阵相乘，实际上就是选取权重矩阵中对应的一行。

    

### Transformer的编码器

![diagram.drawio](./assets/diagram.drawio-1797399173903-2.svg)

接下来说明：Transform是怎么样一层层编码，得到一个好的特征的呢？

我们沿用 `Je suis étudiant` 这一例子来讲解。

#### 编码器的输入

在上面，我们得到了`Je suis étudiant` 这段话 从 **输入** 到 **嵌入层**进行输出，嵌入层的计算结果为：
\[
E= \begin{bmatrix} 0.2&0.5&0.1&0.8\\ 0.3&0.1&0.7&0.4\\ 0.9&0.2&0.3&0.6 \end{bmatrix}_{3\times4}
\]
在Transformer编码器中，我们需要将 矩阵$E$ 按行拆分，得到3个Token的特征向量：
\[
\begin{aligned} x_1&=\begin{bmatrix}0.2&0.5&0.1&0.8\end{bmatrix}\\ x_2&=\begin{bmatrix}0.3&0.1&0.7&0.4\end{bmatrix}\\ x_3&=\begin{bmatrix}0.9&0.2&0.3&0.6\end{bmatrix} \end{aligned}
\]

####  加入位置编码（Positional Encoding）

\[
\underbrace{X}_{\substack{\text{One-Hot 输入矩阵}\\3\times3}} \xrightarrow{\text{Input Embedding}} \underbrace{E}_{\substack{\text{嵌入特征矩阵}\\3\times4}} \xrightarrow{\text{Positional Encoding}} \underbrace{H_0}_{\substack{\text{Encoder 输入矩阵}\\3\times4}}
\]

- **什么是位置编码？**

  **位置编码（Positional Encoding，PE）** 是 Transformer 中一种将 Token 在输入序列中的位置信息编码为向量的机制，用于弥补自注意力机制本身无法感知序列顺序的缺陷，使模型能够感知 Token 的绝对位置以及学习 Token 之间的相对位置关系。

- **为什么需要加入位置编码？**

  > [!NOTE]
  >
  > **自注意力机制**：是一种通过计算同一序列中各个 Token 之间的关联程度，对各个 Token 的特征进行加权求和，从而使每个 Token 的特征表示融合整个序列中相关上下文信息的机制。
  >
  > 其核心目的在于：**让每个 Token 根据自身的需求，从序列中的所有 Token（包括自身）提取有用的特征信息，从而得到更加丰富的、具有上下文语义的特征表示。**

  - Transformer 使用自注意力机制（Self-Attention）来提取 Token 之间的关系，但是**自注意力机制本身并不具备感知 Token 先后顺序的能力**。

  - 例如，下面两个句子：

    - 我喜欢你
    - 你喜欢我

    虽然包含的词相同，但是由于词语的位置不同，表达的含义也不同。

    如果仅使用 **输入嵌入层（Input Embedding）**，同一个 Token 无论出现在什么位置，得到的初始嵌入向量都是相同的。

    因此，Transformer 需要引入**位置编码（Positional Encoding），为每个 Token 的特征向量补充位置信息**。

- **举个例子**

  - 假设位置编码矩阵为：
    \[
    P\approx \begin{bmatrix} 0&1&0&1\\ 0.8415&0.5403&0.0100&0.9999\\ 0.9093&-0.4161&0.0200&0.9998 \end{bmatrix}_{3\times4}
    \]

  - 将 嵌入层输出矩阵 \(E\) 与 位置编码矩阵 \(P\) 相加：
    \[
    \begin{aligned} H_0&=E+P\\ &=\begin{bmatrix} 0.2&0.5&0.1&0.8\\ 0.3&0.1&0.7&0.4\\ 0.9&0.2&0.3&0.6 \end{bmatrix} + \begin{bmatrix} 0&1&0&1\\ 0.8415&0.5403&0.0100&0.9999\\ 0.9093&-0.4161&0.0200&0.9998 \end{bmatrix}\\ &=\begin{bmatrix} 0.2000&1.5000&0.1000&1.8000\\ 1.1415&0.6403&0.7100&1.3999\\ 1.8093&-0.2161&0.3200&1.5998 \end{bmatrix}_{3\times4} \end{aligned}
    \]
    表达式为：
    $$
    \underbrace{H_0}_{\substack{\text{融合位置信息后的特征矩阵}\\3\times4}}
    =
    \underbrace{E}_{\substack{\text{嵌入层输出矩阵}\\3\times4}}
    +
    \underbrace{P}_{\substack{\text{位置编码矩阵}\\3\times4}}
    $$
    怎么理解这个表达式呢？简单来说：

    - **输入嵌入（Input Embedding）**：将 Token 的内容信息转换为向量。
    - **位置编码（Positional Encoding）**：将 Token 的位置信息转换为向量。

    - 两者相加，使 Token 的特征向量同时包含**内容信息**和**位置信息**。



#### 自注意力层（Self-Attention）

\[
\underbrace{H_0}_{\substack{\text{Encoder 输入矩阵}\\3\times4}} \xrightarrow{\text{Self-Attention}} \underbrace{Z}_{\substack{\text{上下文特征矩阵}\\3\times4}}
\]

- **什么是自注意力机制？**

  通过计算同一序列中各个 Token 之间的关联程度，对各个 Token 的特征进行加权求和，从而使**每个 Token 的特征表示**融合**整个序列中相关上下文信息**的机制。

- **为什么需要自注意力机制？**

  目前，我们已经完成了两个操作：

  | 操作                            | 解决的问题                        |
  | ------------------------------- | --------------------------------- |
  | Input Embedding（嵌入层）       | 什么是Token？                     |
  | Positional Encoding（位置编码） | Token 在什么位置？                |
  | Self-Attention（自注意力）      | Token 与其他 Token 存在什么关系？ |

  虽然此时每个 Token 已经具有自身的特征和位置信息，但是 **不同 Token 之间还没有进行信息交互**。

  经过自注意力机制后：

  - `Je` 的特征可以融合 `suis` 和 `étudiant` 的信息。
  - `suis` 的特征可以融合 `Je` 和 `étudiant` 的信息。
  - `étudiant` 的特征可以融合 `Je` 和 `suis` 的信息。


- <font color="red">单头自注意力机制</font> 与 <font color="red">多头自注意力机制</font>


  - **单头注意力机制**：通过一组可学习的权重矩阵 \(W_Q、W_K、W_V\)，将输入特征映射为 Query、Key 和 Value，计算一组注意力权重，并根据注意力权重对 Value 特征进行加权求和，使每个 Token 融合序列中的相关上下文信息。
  - **多头注意力机制**：通过多组独立的可学习权重矩阵，将相同的输入特征映射到不同的特征子空间，并行执行多个自注意力运算，最后将各个注意力头的输出进行拼接和线性变换，使模型能够**从多个角度学习 Token 之间的关联关系**，获得更加丰富的上下文特征。

  - **已经存在单头注意力机制了，为什么还需要多头注意力机制呢？**

    因为 **Token 之间可能同时存在多种不同类型的关联关系，而单头自注意力机制只有一组注意力权重，难以独立地表达多种关联关系。**

    举个例子：

    ```
    Je       suis       étudiant
    我        是          学生
    ```

    - 对于 `suis` 这个 Token，可以从不同角度分析它与其他 Token 的关系：

      | 关注角度         | 主要关注对象 | 关注的内容             |
      | ---------------- | ------------ | ---------------------- |
      | 主谓关系         | Je           | 谁是学生？             |
      | 谓语与表语的关系 | étudiant     | 是什么身份？           |
      | 自身特征         | suis         | 当前词的含义及语法特征 |

    - **单头自注意力机制**

      假设在编码 `suis` 时，计算得到一组注意力权重：
      \[
      \begin{array}{c|ccc} \text{Token}&\text{Je}&\text{suis}&\text{étudiant}\\ \hline \text{注意力权重}&0.4&0.2&0.4 \end{array}
      \]
      加权求和：
      \[
      z_{\text{suis}}= 0.4v_{\text{Je}}+ 0.2v_{\text{suis}}+ 0.4v_{\text{étudiant}}
      \]
      单头自注意力机制使用同一组注意力权重对 Value 向量进行加权求和，将不同 Token 的相关信息融合到一个输出向量中。

      它可以同时关注多个 Token，但只有一种**注意力权重分配方式**。

    - **多头自注意力机制**

      假设存在三个注意力头，每个注意力头都拥有独立的 \(W_Q、W_K、W_V\)。

      不同的注意力头可能学习到不同的关联关系。

      | 注意力头 | Je      | suis    | étudiant | 可能关注的关系   |
      | -------- | ------- | ------- | -------- | ---------------- |
      | Head 1   | **0.8** | 0.1     | 0.1      | 主谓关系         |
      | Head 2   | 0.1     | 0.1     | **0.8**  | 谓语与表语的关系 |
      | Head 3   | 0.1     | **0.8** | 0.1      | 自身特征         |

      分别进行加权求和：
      \[
      \begin{aligned} z_{\text{suis}}^{(1)}&=0.8v_{\text{Je}}^{(1)}+0.1v_{\text{suis}}^{(1)}+0.1v_{\text{étudiant}}^{(1)}\\ z_{\text{suis}}^{(2)}&=0.1v_{\text{Je}}^{(2)}+0.1v_{\text{suis}}^{(2)}+0.8v_{\text{étudiant}}^{(2)}\\ z_{\text{suis}}^{(3)}&=0.1v_{\text{Je}}^{(3)}+0.8v_{\text{suis}}^{(3)}+0.1v_{\text{étudiant}}^{(3)} \end{aligned}
      \]
      最后，将三个注意力头的输出进行**拼接**和**线性变换**：
      \[
      \underbrace{z_{\text{suis}}}_{\text{多头注意力的输出特征向量}}
      =
      \underbrace{
          \operatorname{Concat}\left(
              \underbrace{z_{\text{suis}}^{(1)}}_{\text{第 1 个头的输出}},
              \underbrace{z_{\text{suis}}^{(2)}}_{\text{第 2 个头的输出}},
              \underbrace{z_{\text{suis}}^{(3)}}_{\text{第 3 个头的输出}}
          \right)
      }_{\text{将各个注意力头的输出特征向量进行拼接}}
      \underbrace{W_O}_{\text{可学习的输出权重矩阵}}
      \]
      这样，不同注意力头提取的特征就能够融合到最终的输出特征向量中。

      > [!NOTE]
      >
      > 上述注意力权重仅用于演示，实际训练中并不会人为指定每个注意力头关注什么，而是由模型自主学习，也不保证每个头都具有明确且不同的语义功能。



##### 单头自注意力机制（Single-Head Self-Attention）

\[
\underbrace{H_0}_{\substack{\text{输入特征矩阵}\\3\times4}} \xrightarrow{\text{Single-Head Self-Attention}} \underbrace{Z_1}_{\substack{\text{上下文特征矩阵}\\3\times2}}
\]

![single_head_self_attention.drawio](./assets/single_head_self_attention.drawio.svg)

- **单头自注意力机制的数学表示**

  - 自注意力层的输入：融合位置信息后的特征矩阵$H_0$

  - 引入\(Q、K、V\)

    - 什么是\(Q、K、V\)？

      | 符号  | 名称          | 通俗理解                   |
      | ----- | ------------- | -------------------------- |
      | \(Q\) | Query（查询） | 我需要查找什么信息？       |
      | \(K\) | Key（键）     | 我可以通过什么特征被匹配？ |
      | \(V\) | Value（值）   | 我实际能够提供什么信息？   |

      例如，当 `Je` 想要获取其他 Token 的上下文信息时：

      - 使用 `Je` 的 Query 与所有 Token 的 Key 进行匹配。
      - 根据匹配结果，计算对每个 Token 的注意力权重。
      - 根据这些权重，提取并融合所有 Token 的 Value。

    - 通过三个权重矩阵得到 Q、K、V
      \[
      \begin{aligned} Q&=H_0W_Q \qquad \text{（Query，查询矩阵）}\\ K&=H_0W_K \qquad \text{（Key，键矩阵）}\\ V&=H_0W_V \qquad \text{（Value，值矩阵）} \end{aligned}
      \]

    - 然后计算自注意力：
      \[
      \operatorname{Attention}(Q,K,V) = \underbrace{ \operatorname{softmax} \left( \frac{QK^T}{\sqrt{d_k}} \right) }_{\text{注意力权重矩阵 }A} V
      \]
      其中 \(d_k\) 表示 **Key 向量的特征维度**

- **举个例子**

  沿用 `Je suis étudiant` 的例子：

  - **自注意力层的输入**

    经过输入嵌入层和位置编码之后，我们已经得到了：
    $$
    H_0=E+P\approx \begin{bmatrix} 0.2000&1.5000&0.1000&1.8000\\ 1.1415&0.6403&0.7100&1.3999\\ 1.8093&-0.2161&0.3200&1.5998 \end{bmatrix}_{3\times4}
    $$
    将矩阵按行拆分：

    | Token    | 特征向量                             |
    | -------- | ------------------------------------ |
    | Je       | \(x_1=[0.2,1.5,0.1,1.8]\)            |
    | suis     | \(x_2=[1.1415,0.6403,0.71,1.3999]\)  |
    | étudiant | \(x_3=[1.8093,-0.2161,0.32,1.5998]\) |

    此时，每个 Token 的特征只包含自身的**嵌入信息**和**位置信息**，还没有融合**当前句子中其他 Token 的信息**。

    > **自注意力机制的目的，就是让这三个 Token 之间进行信息交互。**

  - **同一个输入矩阵 \(H_0\)，经过三个不同的线性变换，产生三个不同的特征矩阵$Q,K,V$。**

    - 假设 三个权重矩阵$W$ 分别为：

      > [!NOTE]
      >
      > 注意，这里的三个权重矩阵是为了方便手动计算而人为设置的。
      >
      > 实际模型中的 \(W_Q、W_K、W_V\) 都是通过训练学习得到的，并不是简单地选取原始向量中的某几个维度。

      \[
      W_Q= \begin{bmatrix} 1&0\\ 0&1\\ 0&0\\ 0&0 \end{bmatrix},\qquad W_K= \begin{bmatrix} 1&0\\ 0&0\\ 0&1\\ 0&0 \end{bmatrix},\qquad W_V= \begin{bmatrix} 0&0\\ 0&0\\ 1&0\\ 0&1 \end{bmatrix}
      \]

      - 以 `Je` 为例，其原始特征向量为：
        $$
        x_1=\begin{bmatrix}0.2&1.5&0.1&1.8\end{bmatrix}
        $$
        分别计算它的 Query、Key 和 Value：
        $$
        q_1=x_1W_Q=
        \begin{bmatrix}0.2&1.5&0.1&1.8\end{bmatrix}
        \begin{bmatrix}
        1&0\\
        0&1\\
        0&0\\
        0&0
        \end{bmatrix}
        =
        \begin{bmatrix}0.2&1.5\end{bmatrix}
        $$

        $$
        k_1=x_1W_K=
        \begin{bmatrix}0.2&1.5&0.1&1.8\end{bmatrix}
        \begin{bmatrix}
        1&0\\
        0&0\\
        0&1\\
        0&0
        \end{bmatrix}
        =
        \begin{bmatrix}0.2&0.1\end{bmatrix}
        $$

        $$
        v_1=x_1W_V=
        \begin{bmatrix}0.2&1.5&0.1&1.8\end{bmatrix}
        \begin{bmatrix}
        0&0\\
        0&0\\
        1&0\\
        0&1
        \end{bmatrix}
        =
        \begin{bmatrix}0.1&1.8\end{bmatrix}
        $$

        同理，可以计算剩余两个 Token 的 Query、Key 和 Value。

      - 然后，我们得到完整的 Q、K、V 矩阵
        $$
        \underbrace{Q}_{3\times2}=H_0W_Q=
        \begin{bmatrix}
        0.2000&1.5000\\
        1.1415&0.6403\\
        1.8093&-0.2161
        \end{bmatrix}
        $$

        $$
        \underbrace{K}_{3\times2}=H_0W_K=
        \begin{bmatrix}
        0.2000&0.1000\\
        1.1415&0.7100\\
        1.8093&0.3200
        \end{bmatrix}
        $$

        $$
        \underbrace{V}_{3\times2}=H_0W_V=
        \begin{bmatrix}
        0.1000&1.8000\\
        0.7100&1.3999\\
        0.3200&1.5998
        \end{bmatrix}
        $$

  - **使用 Query 和 Key 计算匹配程度**

    > 我们以 `Je`这个Token 为例，看其如何获取整个句子的上下文信息，也就是说我们对 `Je` 进行 <font color="red">信息交互</font>

    - 使用 Query 和 Key 计算匹配程度

      - 在上面，我们得到`Je` 的查询向量为：
        $$
        q_1=\begin{bmatrix}0.2&1.5\end{bmatrix}
        $$
      
    - 分别与三个 Token 的 Key 进行点积运算：
        $$
        \begin{aligned} q_1k_1^T&=0.2\times0.2+1.5\times0.1=0.19\\ q_1k_2^T&=0.2\times1.1415+1.5\times0.71=1.2933\\ q_1k_3^T&=0.2\times1.8093+1.5\times0.32=0.84186 \end{aligned}
        $$
        其实这个可以使用矩阵形式来表达：
        \[
        \underbrace{ \begin{bmatrix}0.2&1.5\end{bmatrix} }_{q_1} \underbrace{ \begin{bmatrix} 0.2&1.1415&1.8093\\ 0.1&0.71&0.32 \end{bmatrix} }_{K^T} = \begin{bmatrix} 0.19&1.2933&0.84186 \end{bmatrix}
        \]
    
    - 再除以 \(\sqrt{d_k}=\sqrt{2}\)，得到缩放后的注意力得分：
        $$
        \underbrace{s_1}_{\text{Je 的注意力得分}}
        =
        \frac{
        \overbrace{q_1}^{\text{Je 的查询向量}}
        \overbrace{K^T}^{\text{所有 Token 的键矩阵转置}}
        }{
        \underbrace{\sqrt{d_k}}_{\text{缩放因子}}
        }
        \approx
        \underbrace{
        \begin{bmatrix}
        0.1344&0.9145&0.5953
        \end{bmatrix}
        }_{\text{Je 对三个 Token 的注意力得分}}
        $$
    
    现在我们得到了 `Je` 的注意力得分$s_1$，这个注意力得分是什么意思呢？
    
    | 当前 Token | 被关注的 Token | 注意力得分 |
      | ---------- | -------------- | ---------- |
      | Je         | Je             | 0.1344     |
      | Je         | suis           | 0.9145     |
      | Je         | étudiant       | 0.5953     |
    
    **得分越高，表示在当前注意力头中，Query 与对应 Key 的匹配程度越高。**
    
  - **使用 Softmax 得到注意力权重**
    \[
    \underbrace{ \begin{bmatrix} 0.1344&0.9145&0.5953 \end{bmatrix} }_{\substack{\text{注意力得分 }s_1\\\text{衡量 Query 与 Key 的匹配程度}}} \xrightarrow{\text{Softmax}} \underbrace{ \begin{bmatrix} 0.2098&0.4577&0.3326 \end{bmatrix} }_{\substack{\text{注意力权重 }a_1\\\text{决定各 Value 的信息融合比例}}}
    \]
    为了方便后续计算，我们使用Softmax对上面得到的 注意力得分$s_1$ 进行**归一化**
    \[
    \underbrace{a_1}_{\text{Je 的注意力权重}}
    =
    \underbrace{\operatorname{Softmax}}_{\text{归一化函数}}
    \left(
    \underbrace{s_1}_{\text{注意力得分}}
    \right)
    \approx
    \begin{bmatrix}
    \underbrace{0.2098}_{\text{Je}}&
    \underbrace{0.4577}_{\text{suis}}&
    \underbrace{0.3326}_{\text{étudiant}}
    \end{bmatrix}
    \]
    那么我们就得到了 `Je` 对 三个Token（`Je`,`suis`,`étudiant`） 的注意力权重

    | Token    | Weight |
    | -------- | ------ |
    | Je       | 20.98  |
    | suis     | 45.77  |
    | étudiant | 33.26  |

    那么我们得到的结论是：根据本例假设的权重矩阵，`Je` 将更多地关注 `suis`，其次是 `étudiant`，最后是自身。

  - **根据注意力权重融合 Value**

    现在我们已经知道 `Je` 应该关注每个 Token 多少，接下来就需要真正获取它们的信息。而 <font color="red">这些信息来自 Value 向量</font>。
    \[
    \begin{aligned}
    \underbrace{z_1}_{\text{Je 的上下文特征向量}}
    &=
    \overbrace{0.2098}^{\text{注意力权重}}
    \underbrace{v_1}_{\text{Je 的 Value}}
    +
    \overbrace{0.4577}^{\text{注意力权重}}
    \underbrace{v_2}_{\text{suis 的 Value}}
    +
    \overbrace{0.3326}^{\text{注意力权重}}
    \underbrace{v_3}_{\text{étudiant 的 Value}}
    \\[10pt]
    &\approx
    0.2098\underbrace{\begin{bmatrix}0.1&1.8\end{bmatrix}}_{v_1}
    +
    0.4577\underbrace{\begin{bmatrix}0.71&1.3999\end{bmatrix}}_{v_2}
    +
    0.3326\underbrace{\begin{bmatrix}0.32&1.5998\end{bmatrix}}_{v_3}
    \\[10pt]
    &\approx
    \underbrace{\begin{bmatrix}0.4523&1.5503\end{bmatrix}}_{\text{融合三个 Token 信息后的新特征向量}}
    \end{aligned}
    \]
    写成矩阵计算的形式就是：
    \[
    \underbrace{ \begin{bmatrix} 0.2098&0.4577&0.3326 \end{bmatrix} }_{\substack{\text{Je的注意力权重}\\1\times3}} \underbrace{ \begin{bmatrix} 0.1&1.8\\ 0.71&1.3999\\ 0.32&1.5998 \end{bmatrix} }_{\substack{\text{Value 矩阵}\\3\times2}} \approx \underbrace{ \begin{bmatrix}0.4523&1.5503\end{bmatrix} }_{\substack{\text{Je 的上下文特征}\\1\times2}}
    \]
    此时，`Je` 的新特征 \(z_1\) 就融合了三个 Token 的信息。
    
    **这就是自注意力机制实现上下文信息交互的具体过程。**



##### 多头自注意力机制（Multi-Head Self-Attention）

\[
\underbrace{H_0}_{\substack{\text{输入特征}\\3\times4}}
\xrightarrow{\text{两个注意力头}}
\underbrace{(Z_1,Z_2)}_{\substack{\text{各头上下文特征}\\(3\times2,\;3\times2)}}
\xrightarrow{\text{Concat}}
\underbrace{Z_{\text{concat}}}_{\substack{\text{拼接特征}\\3\times4}}
\xrightarrow{\text{Linear}}
\underbrace{Z}_{\substack{\text{最终上下文特征}\\3\times4}}
\]

![multi_head_self_attention.drawio](./assets/multi_head_self_attention.drawio.svg)

- **多头自注意力机制的数学表示**

  - **确定注意力头数量与特征维度**

    假设：
    \[
    \begin{aligned} d_{\text{model}}&=4\\ h&=2\\ d_k=d_v&=\frac{d_{\text{model}}}{h}=\frac{4}{2}=2 \end{aligned}
    \]
    其中：

    | 符号                 | 含义                               | 本例取值 |
    | -------------------- | ---------------------------------- | -------- |
    | \(n\)                | 输入序列长度                       | 3        |
    | \(d_{\text{model}}\) | 模型维度                           | 4        |
    | \(h\)                | 注意力头数量                       | 2        |
    | \(d_k\)              | 每个注意力头的 Query、Key 向量维度 | 2        |
    | \(d_v\)              | 每个注意力头的 Value 向量维度      | 2        |

    这里采用原始 Transformer 中常见的维度设置，即 \(d_k=d_v=d_{\text{model}}/h\)。

  - **为每个注意力头设置独立的权重矩阵**

    > 在**单头自注意力机制**中，我们只设置一组权重矩阵：
    > \[
    > W_Q,\quad W_K,\quad W_V
    > \]

    - 对于**多头自注意力机制**，每个**注意力头**都有自己的一组**权重矩阵**：

      <p style="text-align: center;">（这里举例2个注意力头）</p>

      $$
      \begin{aligned} \text{Head 1:}\quad&W_Q^{(1)},\quad W_K^{(1)},\quad W_V^{(1)}\\ \text{Head 2:}\quad&W_Q^{(2)},\quad W_K^{(2)},\quad W_V^{(2)} \end{aligned}
      $$

    - 同一个输入矩阵 \(H_0\)，分别经过这两组权重矩阵进行线性变换。
      $$
      \begin{aligned} Q^{(i)}&=H_0W_Q^{(i)}\\ K^{(i)}&=H_0W_K^{(i)}\\ V^{(i)}&=H_0W_V^{(i)} \end{aligned} \qquad i=1,2,\ldots,h
      $$
      其中，上标 \((i)\) 表示第 \(i\) 个注意力头。

    - 每个权重矩阵的维度为：
      $$
      W_Q^{(i)},W_K^{(i)}\in\mathbb{R}^{d_{\text{model}}\times d_k}
      $$

      $$
      W_V^{(i)}\in\mathbb{R}^{d_{\text{model}}\times d_v}
      $$

  - **每个注意力头独立计算自注意力**
    \[
    \underbrace{Z_i}_{\text{第 }i\text{ 个注意力头的输出}} = \underbrace{ \operatorname{Softmax}\left( \frac{Q^{(i)}(K^{(i)})^T}{\sqrt{d_k}} \right) }_{\text{第 }i\text{ 个注意力头的注意力权重矩阵 }A^{(i)}} \underbrace{V^{(i)}}_{\text{第 }i\text{ 个注意力头的值矩阵}}
    \]

  -  **拼接所有注意力头的输出**
    \[
    \underbrace{Z_{\text{concat}}}_{n\times(hd_v)} = \operatorname{Concat} \left( \underbrace{Z_1}_{n\times d_v}, \underbrace{Z_2}_{n\times d_v}, \ldots, \underbrace{Z_h}_{n\times d_v} \right)
    \]
    **Concat** 表示沿着特征维度进行拼接，而不是沿着序列长度进行拼接。

  - **对拼接后的特征进行线性变换**
    $$
    \underbrace{Z}_{n\times d_{\text{model}}}
    =
    \underbrace{Z_{\text{concat}}}_{n\times(hd_v)}
    \underbrace{W^O}_{(hd_v)\times d_{\text{model}}}
    $$
    其中：

    - \(Z\)：多头自注意力机制最终输出的特征矩阵

    - \(Z_{\text{concat}}\)：所有注意力头的输出拼接后的特征矩阵

    - \(W^O\) ：可学习的输出投影矩阵

- **举个例子**

  > 沿用 `Je suis étudiant` 的例子，假设使用两个注意力头（Head 1、Head 2）。

  - **多头自注意力层的输入**

    - 经过输入嵌入层和位置编码之后，我们已经得到了：
      \[
      H_0=E+P\approx \begin{bmatrix} 0.2000&1.5000&0.1000&1.8000\\ 1.1415&0.6403&0.7100&1.3999\\ 1.8093&-0.2161&0.3200&1.5998 \end{bmatrix}_{3\times4}
      \]
      将矩阵按行拆分：

      | Token    | 特征向量                             |
      | -------- | ------------------------------------ |
      | Je       | \(x_1=[0.2,1.5,0.1,1.8]\)            |
      | suis     | \(x_2=[1.1415,0.6403,0.71,1.3999]\)  |
      | étudiant | \(x_3=[1.8093,-0.2161,0.32,1.5998]\) |

    - **两个注意力头的输入都是完整的 \(H_0\)，而不是将 \(H_0\) 拆分成两个矩阵分别输入。**

  - **第一个注意力头（Head 1）**

    1. 假设第一组权重矩阵
       $$
       W_Q^{(1)}=
       \begin{bmatrix}
       1&0\\
       0&1\\
       0&0\\
       0&0
       \end{bmatrix},\qquad
       W_K^{(1)}=
       \begin{bmatrix}
       1&0\\
       0&0\\
       0&1\\
       0&0
       \end{bmatrix},\qquad
       W_V^{(1)}=
       \begin{bmatrix}
       0&0\\
       0&0\\
       1&0\\
       0&1
       \end{bmatrix}
       $$

    2. 计算 Q、K、V
       $$
       \underbrace{Q^{(1)}}_{3\times2}
       =H_0W_Q^{(1)}
       =
       \begin{bmatrix}
       0.2000&1.5000\\
       1.1415&0.6403\\
       1.8093&-0.2161
       \end{bmatrix}
       $$

       $$
       \underbrace{K^{(1)}}_{3\times2}
       =H_0W_K^{(1)}
       =
       \begin{bmatrix}
       0.2000&0.1000\\
       1.1415&0.7100\\
       1.8093&0.3200
       \end{bmatrix}
       $$

       $$
       \underbrace{V^{(1)}}_{3\times2}
       =H_0W_V^{(1)}
       =
       \begin{bmatrix}
       0.1000&1.8000\\
       0.7100&1.3999\\
       0.3200&1.5998
       \end{bmatrix}
       $$

    3. 使用 Query 和 Key 计算注意力得分
       $$
       \underbrace{S^{(1)}}_{\substack{\text{Head 1 注意力得分矩阵}\\3\times3}}
       =
       \frac{Q^{(1)}(K^{(1)})^T}{\sqrt{2}}
       \approx
       \begin{bmatrix}
       0.1344&0.9145&0.5953\\
       0.2067&1.2428&1.6053\\
       0.2406&1.3519&2.2659
       \end{bmatrix}
       $$

    4. 使用 Softmax 得到注意力权重

       对注意力得分矩阵中的每一行分别执行 Softmax：
       \[
       \underbrace{A^{(1)}}_{\substack{\text{Head 1 注意力权重矩阵}\\3\times3}}
       =
       \operatorname{Softmax}(S^{(1)})
       \approx
       \begin{bmatrix}
       0.2098&0.4577&0.3326\\
       0.1271&0.3582&0.5147\\
       0.0861&0.2616&0.6524
       \end{bmatrix}
       \]
       对应的注意力权重如下：

       | 当前 Token ↓ / 被关注的 Token → |     Je |       suis |   étudiant |
       | ------------------------------- | -----: | ---------: | ---------: |
       | Je                              | 20.98% | **45.77%** |     33.26% |
       | suis                            | 12.71% |     35.82% | **51.47%** |
       | étudiant                        |  8.61% |     26.16% | **65.24%** |


    5. 根据注意力权重融合 Value
       $$
       \begin{aligned}
       \underbrace{Z_1}_{\text{Head 1 的输出}}
       &=A^{(1)}V^{(1)}\\[6pt]
       &\approx
       \underbrace{
       \begin{bmatrix}
       0.2098&0.4577&0.3326\\
       0.1271&0.3582&0.5147\\
       0.0861&0.2616&0.6524
       \end{bmatrix}
       }_{3\times3}
       \underbrace{
       \begin{bmatrix}
       0.1000&1.8000\\
       0.7100&1.3999\\
       0.3200&1.5998
       \end{bmatrix}
       }_{3\times2}\\[6pt]
       &\approx
       \begin{bmatrix}
       0.4523&1.5503\\
       0.4317&1.5536\\
       0.4031&1.5647
       \end{bmatrix}_{3\times2}
       \end{aligned}
       $$
       至此，第一个注意力头完成计算，得到了三个 Token 在第一个特征空间中的上下文特征。

  - **第二个注意力头（Head 2）**

    > 第二个注意力头的计算过程与第一个注意力头完全相同，唯一的区别是使用了另一组权重矩阵。

    1. 假设第二组权重矩阵
       $$
       W_Q^{(2)}=
       \begin{bmatrix}
       0&0\\
       0&0\\
       1&0\\
       0&1
       \end{bmatrix},\qquad
       W_K^{(2)}=
       \begin{bmatrix}
       0&0\\
       1&0\\
       0&0\\
       0&1
       \end{bmatrix},\qquad
       W_V^{(2)}=
       \begin{bmatrix}
       1&0\\
       0&1\\
       0&0\\
       0&0
       \end{bmatrix}
       $$

       对比两个注意力头的权重矩阵：

       | 权重矩阵 | Head 1             | Head 2             |
       | -------- | ------------------ | ------------------ |
       | \(W_Q\)  | 提取第 1、2 个特征 | 提取第 3、4 个特征 |
       | \(W_K\)  | 提取第 1、3 个特征 | 提取第 2、4 个特征 |
       | \(W_V\)  | 提取第 3、4 个特征 | 提取第 1、2 个特征 |

       > [!NOTE]
       >
       > 这里仍然是为了方便手动计算而设置的权重矩阵。实际训练过程中，各注意力头会学习不同的线性变换，而不仅仅是选择某几个特征。

    2. 计算 Q、K、V

       使用同一个输入矩阵 \(H_0\)，分别与第二组权重矩阵相乘。

       $$
       \underbrace{Q^{(2)}}_{3\times2}
       =H_0W_Q^{(2)}
       =
       \begin{bmatrix}
       0.1000&1.8000\\
       0.7100&1.3999\\
       0.3200&1.5998
       \end{bmatrix}
       $$

       $$
       \underbrace{K^{(2)}}_{3\times2}
       =H_0W_K^{(2)}
       =
       \begin{bmatrix}
       1.5000&1.8000\\
       0.6403&1.3999\\
       -0.2161&1.5998
       \end{bmatrix}
       $$

       $$
       \underbrace{V^{(2)}}_{3\times2}
       =H_0W_V^{(2)}
       =
       \begin{bmatrix}
       0.2000&1.5000\\
       1.1415&0.6403\\
       1.8093&-0.2161
       \end{bmatrix}
       $$

       可以发现，虽然两个注意力头的输入矩阵相同，但是得到的 \(Q、K、V\) 矩阵不同。

    3. 使用 Query 和 Key 计算匹配程度

       > 为了详细对比不同头对注意力产生的影响，这里仅列举`Je`

       `Je` 在第二个注意力头中的 Query 向量为：
       $$
       q_1^{(2)}=
       \begin{bmatrix}
       0.1&1.8
       \end{bmatrix}
       $$

       分别与三个 Token 的 Key 进行点积运算：

       $$
       \begin{aligned}
       q_1^{(2)}(k_1^{(2)})^T
       &=0.1\times1.5+1.8\times1.8=3.39\\
       q_1^{(2)}(k_2^{(2)})^T
       &=0.1\times0.6403+1.8\times1.3999=2.58385\\
       q_1^{(2)}(k_3^{(2)})^T
       &=0.1\times(-0.2161)+1.8\times1.5998=2.85803
       \end{aligned}
       $$

       写成矩阵形式：

       $$
       \underbrace{
       \begin{bmatrix}
       0.1&1.8
       \end{bmatrix}
       }_{q_1^{(2)}}
       \underbrace{
       \begin{bmatrix}
       1.5&0.6403&-0.2161\\
       1.8&1.3999&1.5998
       \end{bmatrix}
       }_{(K^{(2)})^T}
       =
       \begin{bmatrix}
       3.39&2.58385&2.85803
       \end{bmatrix}
       $$

       再除以缩放因子 \(\sqrt{d_k}=\sqrt{2}\)：

       $$
       \underbrace{s_1^{(2)}}_{\substack{\text{Je 在 Head 2 中}\\\text{的注意力得分}}}
       =
       \frac{q_1^{(2)}(K^{(2)})^T}{\sqrt{d_k}}
       \approx
       \begin{bmatrix}
       2.3971&1.8271&2.0209
       \end{bmatrix}
       $$
    
    4. 使用 Softmax 得到注意力权重
       $$
       \underbrace{a_1^{(2)}}_{\substack{\text{Je 在 Head 2 中}\\\text{的注意力权重}}}
       =
       \operatorname{Softmax}(s_1^{(2)})
       \approx
       \begin{bmatrix}
       \underbrace{0.4440}_{\text{Je}}&
       \underbrace{0.2511}_{\text{suis}}&
       \underbrace{0.3048}_{\text{étudiant}}
       \end{bmatrix}
       $$
    
       - 现在，我们可以对比 `Je` 在两个注意力头中的注意力权重。
    
         | 被关注的 Token | Head 1     | Head 2     |
         | -------------- | ---------- | ---------- |
         | Je             | 20.98%     | **44.40%** |
         | suis           | **45.77%** | 25.11%     |
         | étudiant       | 33.26%     | 30.48%     |
    
         可以发现：
    
         - **Head 1：** `Je` 更关注 `suis`。
         - **Head 2：** `Je` 更关注自身。
    
       - 同理，对另外两个 Token 执行相同的计算，得到完整的注意力得分矩阵：
         \[
         \underbrace{S^{(2)}}_{3\times3} = \frac{Q^{(2)}(K^{(2)})^T}{\sqrt{2}} \approx \begin{bmatrix} 2.3971&1.8271&2.0209\\ 2.5349&1.7072&1.4751\\ 2.3756&1.7285&1.7608 \end{bmatrix}
         \]
         对每一行执行 Softmax，得到完整的注意力权重矩阵：
    
         \[ \underbrace{A^{(2)}}_{\substack{\text{Head 2 注意力权重矩阵}\\3\times3}} = \operatorname{Softmax}(S^{(2)}) \approx \begin{bmatrix} 0.4440&0.2511&0.3048\\ 0.5607&0.2450&0.1943\\ 0.4844&0.2536&0.2620 \end{bmatrix} \]
    
    5. 根据注意力权重融合 Value
    
       以 `Je` 为例，按照第二个注意力头计算出的注意力权重，对第二个注意力头的 Value 向量进行加权求和：
       \[
       \begin{aligned} \underbrace{z_1^{(2)}}_{\text{Je 在 Head 2 中的上下文特征}} &\approx \overbrace{0.4440}^{\text{注意力权重}} \underbrace{v_1^{(2)}}_{\text{Je 的 Value}} + \overbrace{0.2511}^{\text{注意力权重}} \underbrace{v_2^{(2)}}_{\text{suis 的 Value}} + \overbrace{0.3048}^{\text{注意力权重}} \underbrace{v_3^{(2)}}_{\text{étudiant 的 Value}} \\[10pt] &\approx 0.4440\begin{bmatrix}0.2&1.5\end{bmatrix} + 0.2511\begin{bmatrix}1.1415&0.6403\end{bmatrix} + 0.3048\begin{bmatrix}1.8093&-0.2161\end{bmatrix} \\[10pt] &\approx \begin{bmatrix} 0.9270&0.7610 \end{bmatrix} \end{aligned}
       \]
       将三个 Token 的计算写成矩阵形式：
       \[
       \begin{aligned} \underbrace{Z_2}_{\text{Head 2 的输出}} &=A^{(2)}V^{(2)}\\[6pt] &\approx \underbrace{ \begin{bmatrix} 0.4440&0.2511&0.3048\\ 0.5607&0.2450&0.1943\\ 0.4844&0.2536&0.2620 \end{bmatrix} }_{3\times3} \underbrace{ \begin{bmatrix} 0.2000&1.5000\\ 1.1415&0.6403\\ 1.8093&-0.2161 \end{bmatrix} }_{3\times2}\\[6pt] &\approx \begin{bmatrix} 0.9270&0.7610\\ 0.7434&0.9559\\ 0.8603&0.8324 \end{bmatrix}_{3\times2} \end{aligned}
       \]
       至此，第二个注意力头也完成了计算。

  - **Concat（拼接多个注意力头的输出）**

    - 目前，我们已经通过两个注意力头分别得到了两个上下文特征矩阵。
      $$
      \underbrace{Z_1}_{\substack{\text{Head 1 输出}\\3\times2}} \approx \begin{bmatrix} 0.4523&1.5503\\ 0.4317&1.5536\\ 0.4031&1.5647 \end{bmatrix} \qquad \underbrace{Z_2}_{\substack{\text{Head 2 输出}\\3\times2}} \approx \begin{bmatrix} 0.9270&0.7610\\ 0.7434&0.9559\\ 0.8603&0.8324 \end{bmatrix}
      $$

    - 使用 **Concat操作** 进行特征组合

      数学表示：
      \[
      \begin{aligned} Z_{\text{concat}} &=\operatorname{Concat}(Z_1,Z_2)\\[6pt] &\approx \left[ \begin{array}{cc|cc} 0.4523&1.5503&0.9270&0.7610\\ 0.4317&1.5536&0.7434&0.9559\\ 0.4031&1.5647&0.8603&0.8324 \end{array} \right]_{3\times4} \end{aligned}
      \]
      矩阵维度变化：
      \[
      \underbrace{Z_1}_{3\times2}, \underbrace{Z_2}_{3\times2} \xrightarrow{\text{Concat}} \underbrace{Z_{\text{concat}}}_{3\times4}
      \]
      拼接前后各个 Token 的特征如下：

      | Token    | Head 1           | Head 2           | Concat                           |
      | -------- | ---------------- | ---------------- | -------------------------------- |
      | Je       | [0.4523, 1.5503] | [0.9270, 0.7610] | [0.4523, 1.5503, 0.9270, 0.7610] |
      | suis     | [0.4317, 1.5536] | [0.7434, 0.9559] | [0.4317, 1.5536, 0.7434, 0.9559] |
      | étudiant | [0.4031, 1.5647] | [0.8603, 0.8324] | [0.4031, 1.5647, 0.8603, 0.8324] |

      此时，**每个 Token 同时拥有了两个注意力头学习到的上下文特征**。

  - **Linear（输出线性变换）**

    - 经过 Concat 操作之后，虽然我们已经将两个注意力头的输出拼接到了一起，但是不同注意力头得到的特征还只是 **简单地排列** 在一起。

    - 因此，需要通过一个可学习的权重矩阵 \(W^O\)，对拼接后的特征进行线性变换。
      \[
      \underbrace{Z}_{\substack{\text{最终上下文特征矩阵}\\3\times4}} = \underbrace{Z_{\text{concat}}}_{\substack{\text{拼接后的特征矩阵}\\3\times4}} \underbrace{W^O}_{\substack{\text{输出投影权重矩阵}\\4\times4}}
      \]
      但是，为什么需要线性变换呢？

      回答：Concat 负责将不同注意力头的特征组合到同一个向量中，而 Linear 则能够进一步学习如何融合这些特征，并将输出映射到模型维度 \(d_{\text{model}}\)。而且自注意力机制本身已经具有非线性表达能力，后续的 FFN 又能够进一步进行非线性特征变换，因此没有必要在标准注意力输出投影层中额外引入非线性激活函数。

  - **多头自注意力机制的最终输出**

    经过完整的多头自注意力机制之后，我们得到了：
    \[
    \underbrace{ H_0\approx \begin{bmatrix} 0.2000&1.5000&0.1000&1.8000\\ 1.1415&0.6403&0.7100&1.3999\\ 1.8093&-0.2161&0.3200&1.5998 \end{bmatrix} }_{\substack{\text{输入特征矩阵}\\3\times4}} \xrightarrow{\text{Multi-Head Self-Attention}} \underbrace{ Z\approx \begin{bmatrix} 0.4523&1.5503&0.9270&0.7610\\ 0.4317&1.5536&0.7434&0.9559\\ 0.4031&1.5647&0.8603&0.8324 \end{bmatrix} }_{\substack{\text{上下文特征矩阵}\\3\times4}}
    \]
    对比输入和输出：

    - 输出比输入多了 上下文信息交互
    - 输出比输入多了 融合多个注意力头的特征



#### 残差连接与层归一化（Add & Norm）

<img src="./assets/image-20261216220313979.png" alt="image-20261216220313979" style="zoom:25%;" />
\[
\underbrace{H_0}_{\substack{\text{原始输入特征}\\3\times4}} + \underbrace{Z}_{\substack{\text{多头注意力输出}\\3\times4}} \xrightarrow{\text{Layer Normalization}} \underbrace{H_1}_{\substack{\text{Add \& Norm 输出}\\3\times4}}
\]

\[
\underbrace{H_1}_{\text{输出特征矩阵}} = \underbrace{\operatorname{LayerNorm}}_{\text{层归一化}} \left( \underbrace{ \underbrace{H_0}_{\text{原始输入特征}} + \underbrace{\operatorname{MultiHead}(H_0)}_{\text{上下文特征}} }_{\text{残差连接}} \right)
\]

![add_and_norm.drawio](./assets/add_and_norm.drawio-1797425587137-4.svg)



##### 残差连接

> [!NOTE]
>
> 回顾：**残差连接**
>
> - **残差连接**：将神经网络模块的**原始输入**与**该模块计算得到的输出**直接相加，为原始信息和梯度提供一条直接传递的路径。
>
> - 假设一个神经网络模块为 \(F(x)\)
>
>   普通神经网络：
>   \[
>   y=F(x)
>   \]
>   使用残差连接的神经网络：
>   \[
>   y=\underbrace{x}_{\text{原始输入}}+\underbrace{F(x)}_{\text{网络学习得到的特征}}
>   \]

- **为什么需要残差连接？**

  1. **为原始特征提供直接传递的路径，以防止原始特征被削弱**

     - 在前面的例子中，多头自注意力机制已经对每个 Token 的特征进行了**上下文信息融合**。

     - 但是，经过注意力机制的加权求和及线性变换之后，**原始特征可能被削弱**。

     - 残差连接通过 \[ \underbrace{R}_{\text{残差连接输出}} = \underbrace{H_0}_{\text{原始输入特征}} + \underbrace{Z}_{\text{多头自注意力输出}} \]，让原始特征能够直接参与后续计算，而不是完全依赖注意力机制产生的新特征。

  2. **降低深层网络的学习难度**

     - 在 Transformer 的 Encoder 中：
       \[
       \underbrace{R}_{\text{残差连接输出}} = \underbrace{H_0}_{\text{原始输入特征}} + \underbrace{\operatorname{MultiHead}(H_0)}_{\text{学习到的特征增量}}
       \]
       可以将**多头自注意力模块**理解为：在原始 Token 特征的基础上，学习如何利用上下文信息对特征进行补充和修改。

     - 在实际 Transformer中，我们会遇到这样的情况：

       > **完全不需要修改：** 自注意力模块的输出接近零，原始特征基本不需要补充。

       此时训某一层自注意力机制**没有必要对原始特征进行修改**，那么它只需要学习：
       \[
       \operatorname{MultiHead}(H_0)\approx0
       \]
       残差相加后的结果就可以接近原始输入：
       \[
       R=H_0+\operatorname{MultiHead}(H_0)\approx H_0
       \]
       这里仅讨论 Add 操作，后续 LayerNorm 仍然可能改变特征数值。

  3. **改善反向传播过程**

     以标量形式为例，假设：
     \[
     y=x+F(x)
     \]
     根据链式法则：
     $$
     \frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} \left( \underbrace{1}_{\text{残差连接提供的直接梯度路径}} + \underbrace{\frac{\partial F(x)}{\partial x}}_{\text{经过网络模块的梯度路径}} \right)
     $$
     即使网络模块的局部梯度很小，**残差分支也能为梯度提供直接传播的路径**，从而有助于缓解深层网络的梯度消失问题。

     > [!NOTE]
     >
     > 这并不意味着残差连接可以完全消除梯度消失，尤其是原始 Transformer 中残差相加之后还需要经过 LayerNorm。

- **举个例子**

  > 沿用 `Je suis étudiant` 的例子。

  - 在前面，我们完成了 **多头自注意力层**

    多头自注意力机制的**原始输入**为：
    \[
    H_0\approx \begin{bmatrix} 0.2000&1.5000&0.1000&1.8000\\ 1.1415&0.6403&0.7100&1.3999\\ 1.8093&-0.2161&0.3200&1.5998 \end{bmatrix}_{3\times4}
    \]
    多头自注意力机制的**输出**为：
    \[
    Z\approx \begin{bmatrix} 0.4523&1.5503&0.9270&0.7610\\ 0.4317&1.5536&0.7434&0.9559\\ 0.4031&1.5647&0.8603&0.8324 \end{bmatrix}_{3\times4}
    \]

  - 进行矩阵加法：
    \[
    \begin{aligned} R&=H_0+Z\\[8pt] &\approx \underbrace{ \begin{bmatrix} 0.2000&1.5000&0.1000&1.8000\\ 1.1415&0.6403&0.7100&1.3999\\ 1.8093&-0.2161&0.3200&1.5998 \end{bmatrix} }_{\text{原始输入特征矩阵}} + \underbrace{ \begin{bmatrix} 0.4523&1.5503&0.9270&0.7610\\ 0.4317&1.5536&0.7434&0.9559\\ 0.4031&1.5647&0.8603&0.8324 \end{bmatrix} }_{\text{多头自注意力输出矩阵}} \\[8pt] &\approx \underbrace{ \begin{bmatrix} 0.6523&3.0503&1.0270&2.5610\\ 1.5732&2.1939&1.4534&2.3558\\ 2.2124&1.3486&1.1803&2.4322 \end{bmatrix} }_{\text{残差连接输出矩阵}} \end{aligned}
    \]
    以 `Je` 为例：
    \[
    \underbrace{ \begin{bmatrix}0.2&1.5&0.1&1.8\end{bmatrix} }_{\text{Je 的原始特征}} + \underbrace{ \begin{bmatrix}0.4523&1.5503&0.9270&0.7610\end{bmatrix} }_{\text{Je 的上下文特征}} = \underbrace{ \begin{bmatrix}0.6523&3.0503&1.0270&2.5610\end{bmatrix} }_{\text{Je 的残差连接输出}}
    \]
    此时完成了 Add 操作，矩阵维度仍然保持为 \(3\times4\)。

    接下来需要对这个矩阵进行层归一化。



#####  层归一化（Layer Normalization）

- **什么是层归一化？**

  > [!NOTE]
  >
  > **层归一化**：对单个 Token 的特征向量计算均值和方差，并对其进行**标准化**，再通过可学习的缩放参数和偏移参数**调整特征分布**，从而提高模型训练的稳定性。

  在 Transformer 中，Layer Normalization 是对**每个 Token 的所有特征维度独立进行归一化**。

  ![layer_normalization.drawio](./assets/layer_normalization.drawio.svg)

  也就是说：

  - `Je` 使用自己的四个特征计算均值和方差。
  - `suis` 使用自己的四个特征计算均值和方差。
  - `étudiant` 使用自己的四个特征计算均值和方差。

  **不同 Token 之间不会通过 Layer Normalization 进行信息交互。**

- **为什么需要层归一化？**

  Transformer 通过堆叠多层 Encoder，不断进行**注意力计算**、**残差相加**和**非线性变换**。

  - 随着网络层数增加，中间特征的数值尺度可能发生较大变化，例如：

    | 网络层    | 假设的特征向量       |
    | --------- | -------------------- |
    | Encoder 1 | [0.2, 0.5, 0.1, 0.8] |
    | Encoder 2 | [2, 5, 1, 8]         |
    | Encoder 3 | [20, 50, 10, 80]     |
    | Encoder 4 | [200, 500, 100, 800] |

    这样的每次特征变化几乎10倍，从 **前向传播** 与 **反向传播** 的角度来看，对于神经网络的训练都不友好，具体而言：

    - 对`前向传播`：**Softmax 饱和**

      比如，对比不同输入数值尺度下的注意力权重：

      | Token    | 原始特征 | 特征扩大 10 倍 |
      | -------- | -------- | -------------- |
      | Je       | 20.98%   | 接近 0%        |
      | suis     | 45.77%   | 接近 100%      |
      | étudiant | 33.26%   | 接近 0%        |

    - 对`反向传播`：**梯度消失问题**

      前向传播中的 Softmax 饱和，还会影响反向传播。

      回顾 Softmax 的局部导数：
      \[
      \frac{\partial a_i}{\partial s_j} = \begin{cases} a_i(1-a_i),&i=j\\ -a_ia_j,&i\neq j \end{cases}
      \]
      其中：

      - \(s_j\)：注意力得分。
      - \(a_i\)：经过 Softmax 得到的注意力权重。

  - 因此，Layer Normalization 主要用于：
    - 控制中间特征的数值尺度。
    - 减少不同层之间特征分布的剧烈变化。
    - 改善深层网络的训练稳定性。

- **层归一化的数学表示**

  - **假设某个 Token 的特征向量为**
    \[
    r_i= \begin{bmatrix} r_{i1}&r_{i2}&\cdots&r_{id_{\text{model}}} \end{bmatrix}
    \]

  - **计算均值（Mean）**
    $$
    \underbrace{\mu_i}_{\text{第 }i\text{ 个 Token 的特征均值}} = \frac{1}{d_{\text{model}}} \sum_{j=1}^{d_{\text{model}}}r_{ij}
    $$

  - **计算方差（Variance）**
    $$
    \underbrace{\sigma_i^2}_{\text{第 }i\text{ 个 Token 的特征方差}} = \frac{1}{d_{\text{model}}} \sum_{j=1}^{d_{\text{model}}} (r_{ij}-\mu_i)^2
    $$

  - **进行标准化（Standardization）**
    $$
    \underbrace{\hat r_{ij}}_{\text{标准化后的特征}} = \frac{ \overbrace{r_{ij}-\mu_i}^{\text{减去均值}} }{ \underbrace{\sqrt{\sigma_i^2+\epsilon}}_{\text{标准差（含稳定项）}} }
    $$
    其中，\(\epsilon\) 是一个很小的正常数，用于避免分母为零。

    经过标准化后，每个 Token 的特征满足：
    \[
    \begin{aligned} \operatorname{Mean}(\hat r_i)&=0\\ \operatorname{Var}(\hat r_i)&\approx1 \end{aligned}
    \]

    > [!NOTE]
    >
    > **均值为 0、方差接近 1，并不意味着数据一定服从标准正态分布。**

  - **进行缩放与偏移（Scale & Shift）**
    \[
    \underbrace{h_{ij}}_{\text{最终输出特征}} = \underbrace{\gamma_j}_{\text{可学习的缩放参数}} \underbrace{\hat r_{ij}}_{\text{标准化后的特征}} + \underbrace{\beta_j}_{\text{可学习的偏移参数}}
    \]
    其中：

    - \[ \underbrace{\gamma,\beta}_{\text{两个可学习的参数向量}} \in \underbrace{\mathbb{R}^{d_{\text{model}}}}_{\text{模型维度大小的实数向量空间}} \]，也就是说**每一个特征维度都有自己独立的缩放参数和偏移参数。**

    - \(\gamma\)：缩放参数，用于控制每个特征的缩放比例

    - \(\beta\)：偏移参数，用于控制每个特征的偏移量

    > [!IMPORTANT]
    >
    > 为什么需要 \(\gamma\) 和 \(\beta\)？
    >
    > 因为模型不一定需要始终保持均值为 0、方差为 1 的特征分布，所以引入可学习参数，让模型能够根据任务需求调整标准化后的特征。



#### 前馈神经网络（Feed Forward Network，FFN）

经过多头自注意力机制、残差连接与层归一化之后，我们已经得到了融合上下文信息的特征矩阵 \(H_1\)，接下来需要通过**前馈神经网络对这些特征进行进一步的非线性变换**。
\[
\underbrace{H_1}_{\substack{\text{Add \& Norm 输出矩阵}\\3\times4}} \xrightarrow{\text{Feed Forward Network}} \underbrace{F}_{\substack{\text{非线性变换后的特征矩阵}\\3\times4}}
\]

-  **什么是前馈神经网络？**

  - Transformer 中的**前馈神经网络**，本质上就是之前学习过的**两层全连接神经网络（FCNN）**，中间使用 **ReLU 激活函数**。

    ![transformer_ffn.drawio](./assets/transformer_ffn.drawio.svg)

  - 对应的数学公式为：
    \[
    \underbrace{\operatorname{FFN}(x)}_{\text{前馈网络输出}} = \underbrace{ \max\left(0, \underbrace{xW_1+b_1}_{\text{第一层全连接：升维}} \right) }_{\text{ReLU 非线性变换}} \underbrace{W_2}_{\text{第二层权重}} +\underbrace{b_2}_{\text{第二层偏置}}
    \]
    其中：

    | 符号                 | 含义                 | 原始 Transformer 中的维度 |
    | -------------------- | -------------------- | ------------------------- |
    | \(x\)                | 输入特征向量         | \(1\times512\)            |
    | \(W_1\)              | 第一层全连接权重矩阵 | \(512\times2048\)         |
    | \(b_1\)              | 第一层偏置向量       | \(1\times2048\)           |
    | \(W_2\)              | 第二层全连接权重矩阵 | \(2048\times512\)         |
    | \(b_2\)              | 第二层偏置向量       | \(1\times512\)            |
    | \(d_{\text{model}}\) | 模型维度             | 512                       |
    | \(d_{\text{ff}}\)    | 前馈网络隐藏层维度   | 2048                      |

    整个维度变化过程：
    \[
    \underbrace{x}_{1\times512} \xrightarrow{\text{Linear 1}} \underbrace{xW_1+b_1}_{1\times2048} \xrightarrow{\text{ReLU}} \underbrace{\max(0,xW_1+b_1)}_{1\times2048} \xrightarrow{\text{Linear 2}} \underbrace{\operatorname{FFN}(x)}_{1\times512}
    \]

- **为什么需要前馈神经网络？**

  在前面我们已经完成了以下操作：

  | 操作                            | 解决的问题                        |
  | ------------------------------- | --------------------------------- |
  | Input Embedding（嵌入层）       | 如何表示 Token 的特征？           |
  | Positional Encoding（位置编码） | Token 在什么位置？                |
  | Self-Attention（自注意力）      | 如何融合其他 Token 的上下文信息？ |
  | Add（残差连接）                 | 如何直接传递原始特征？            |
  | Norm（层归一化）                | 如何稳定特征的数值尺度？          |

  - 至此，我们得到了 多个 从不同**特征空间**融合其他 Token 信息的**上下文特征向量**。

  - 现在我们看向一个token，这个 Token 经过多头自注意力机制后，得到了**多个特征向量**（每个特征向量从不同的角度融合了其他 Token 的信息）。又经过 Concat（拼接）和 Linear（线性变换），**这些特征向量被融合成一个统一的特征向量**。但是，目前我们只是通过**线性变换**对这些特征进行了融合，还需要进一步挖掘这些**特征之间更加复杂的非线性关系**。所以我们引出了 **Feed Forward（前馈网络）**。

  - **Feed Forward（前馈网络）**的工作是：**在单个 Token 的不同特征维度之间进行信息交互和非线性变换。**

- **为什么要先扩大维度，再缩小维度？**

  - **流程**：

    原始 Transformer 中：
    $$
    d_{\text{model}}=512,\qquad d_{\text{ff}}=2048
    $$
    也就是说：
    $$
    \underbrace{512}_{\text{原始特征}} \xrightarrow{\text{升维}} \underbrace{2048}_{\text{隐藏层特征}} \xrightarrow{\text{ReLU}} \underbrace{2048}_{\text{非线性特征}} \xrightarrow{\text{降维}} \underbrace{512}_{\text{输出特征}}
    $$

  - **扩大维度：增强特征表达能力**

    - 第一层全连接网络：
      \[
      \underbrace{x}_{1\times512} \underbrace{W_1}_{512\times2048} + \underbrace{b_1}_{1\times2048} = \underbrace{u}_{1\times2048}
      \]
      相当于使用 2048 个神经元，对原来的 512 个特征进行不同的线性组合。

    - 每个隐藏层神经元都可以学习一种不同的特征组合：
      \[
      u_j=\sum_{i=1}^{512}x_iw_{ij}+b_j
      \]
      更宽的隐藏层为模型提供了更多学习复杂特征组合的机会。

  - **缩小维度：恢复模型维度**

    第二层全连接网络将隐藏层学习到的特征重新映射到模型维度：
    \[
    \underbrace{a}_{1\times2048} \underbrace{W_2}_{2048\times512} + \underbrace{b_2}_{1\times512} = \underbrace{f}_{1\times512}
    \]
    这样做有两个目的：

    - 将隐藏层学习到的特征进行组合，形成新的特征表示。
    - 恢复模型维度 \(d_{\text{model}}\)，使后续能够进行残差连接和 Encoder 堆叠。

    > 这里的 4 倍是原始 Transformer 的超参数设计，并不是所有 Transformer 都必须采用 4 倍的隐藏层维度。



### Transformer的解码器

前面我们已经学习完了 Transformer 的 Encoder。通过多层 Encoder 不断进行**上下文信息交互与非线性特征加工**，最终得到了输入序列的上下文特征矩阵。

但是，目前我们只是完成了对输入序列的编码，还没有生成目标序列。

因此，我们引出了 **Decoder（解码器）**。

![image-20261217000302413](./assets/image-20261217000302413.png)

**Decoder 的工作是：结合 Encoder 提供的源序列特征，以及当前已经生成的 Token，预测下一个 Token，从而逐步生成完整的目标序列。**

![masked_multi_head_attention.drawio](./assets/masked_multi_head_attention.drawio.svg)

#### Decoder 的输入

- 我们继续沿用之前的机器翻译例子：

  ```
  源语言：Je suis étudiant
  目标语言：I am a student
  ```

- **Decoder 在推理阶段有两个信息来源：**

  - Encoder 输出的上下文特征矩阵（始终不变）。
  - Decoder 自身已经生成的 Token 序列（不断增长）。【对应下表红色】

  | **预测轮次** | **Encoder 提供的特征** | **Decoder 输入序列**   | **期望预测结果** |
  | ------------ | ---------------------- | ---------------------- | ---------------- |
  | 第 1 次      | \(H_{\text{enc}}\)     | `<BOS>`                | I                |
  | 第 2 次      | \(H_{\text{enc}}\)     | `<BOS> I`              | am               |
  | 第 3 次      | \(H_{\text{enc}}\)     | `<BOS> I am`           | a                |
  | 第 4 次      | \(H_{\text{enc}}\)     | `<BOS> I am a`         | student          |
  | 第 5 次      | \(H_{\text{enc}}\)     | `<BOS> I am a student` | `<EOS>`          |

  这种将已经生成的 Token 作为下一次输入，继续预测下一个 Token 的方式，称为 **自回归生成（Autoregressive Generation）**。

- 🤔但是在上图中我们发现，输入进Decoder的目标序列要右移一位，这是为什么呢？

  - 我们希望 Decoder 学习的是：

    1. **根据当前及之前的 Token，预测下一个 Token。**
    2. 预测的结果的格式是：**预期结果+`<EOS>（表示序列结束了）`**

  - 而在 **训练阶段**，由于我们已经知道正确答案

    例如：

    - 假设训练数据中有这样一组翻译样本：

      | 数据                     | 内容             |
      | ------------------------ | ---------------- |
      | 源语言（Encoder 输入）   | Je suis étudiant |
      | 目标语言（正确翻译结果） | I am a student   |

      由于这是监督学习，因此在训练之前，我们就已经知道正确的翻译结果。

    - 因为我们希望Decoder的预期输出的格式是：**预期结果+`<EOS>（表示序列结束了）`**

      那么我们在训练Transformer模型时，希望 Decoder 输出：`I am a student <EOS>`

      但是Decoder需要 **根据当前及之前的 Token，预测下一个 Token**，如果我们**直接将 `I am a student <EOS>` 作为 Decoder 的输入，同时又将其作为预期输出，那么 Decoder 就可以通过当前位置的 Token 来预测自身**，相当于提前知道了正确答案，而没有真正学习如何预测下一个 Token，即：

      ```
      输入 I       → 预测 I
      输入 am      → 预测 am
      输入 a       → 预测 a
      输入 student → 预测 student
      ```

      因此，我们需要将预期输出序列**整体向右移动一位**，在序列的开头添加 `<BOS>`（表示序列开始了），并移除末尾的 `<EOS>`，作为 Decoder 的输入。

      |              | 位置 0  | 位置 1 | 位置 2 | 位置 3  | 位置 4  |
      | ------------ | ------- | ------ | ------ | ------- | ------- |
      | Decoder 输入 | `<BOS>` | I      | am     | a       | student |
      | 预期输出     | I       | am     | a      | student | `<EOS>` |

      这样，Decoder 的输入与预期输出就错开了一个位置，**使 Decoder 学习的是如何预测下一个 Token，而不是预测当前 Token 自身**，即：

      ```
      输入 <BOS>   → 预测 I
      输入 I       → 预测 am
      输入 am      → 预测 a
      输入 a       → 预测 student
      输入 student → 预测 <EOS>
      ```

  - 但是，仅仅将序列右移一位还不够，因为**普通自注意力机制仍然可以让当前 Token 获取后面 Token 的信息，相当于仍然可以提前看到正确答案**。

    所以我们引出了 **Masked Self-Attention（掩码自注意力机制）**，让当前 Token 只能获取自身及之前 Token 的信息，从而防止未来信息泄露。



#### 掩码多头自注意力机制（Masked Multi-Head Self-Attention）

> **掩码自注意力机制：** 在普通自注意力机制的基础上引入 Mask（掩码），限制每个 Token 只能关注自身以及之前的 Token，不能获取未来 Token 的信息。

- **为什么需要掩码多头自注意力机制？**

  - 假设在训练阶段，Decoder 的输入为：`<BOS> I am a student`

  - 如果直接使用 Encoder 中的**普通自注意力机制**，那么每个 Token 都可以获取其他所有 Token 的信息，如下图所示：

    ![无标题](./assets/无标题-1797438324852-3.svg)

    这就会出现一种情况：当 Decoder 根据 `I` 预测下一个 Token `am` 时，因为没有 Mask，那么 `I` 就可以直接获取 `am` 的信息，相当于模型提前看到了正确答案。这显然**不符合实际推理时的情况**，因为实际翻译过程中，未来的 Token 还没有被生成。

  - 因此，引入 Mask 的目的是**防止未来信息泄露**，**使模型只能根据已经获得的信息预测下一个 Token**。

    ![无标题](./assets/无标题-1797438485404-5.svg)

- **掩码自注意力机制的数学表示**

  回顾之前学习的普通自注意力机制：
  $$
  \operatorname{Attention}(Q,K,V)=\operatorname{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
  $$
  掩码自注意力机制只是在其中增加了一个掩码矩阵 \(M\)：
  $$
  \operatorname{Attention}(Q,K,V)= \underbrace{ \operatorname{Softmax}\left( \underbrace{\frac{QK^T}{\sqrt{d_k}}}_{\text{注意力得分矩阵}} + \underbrace{M}_{\text{掩码矩阵}} \right) }_{\text{掩码后的注意力权重矩阵 }A} V
  $$

- **举个例子**

  > 沿用 `Je suis étudiant` 的翻译任务。
  >
  > 假设我们已经生成了 `I am`，接下来需要预测 `a`。
  >
  > 此时 Decoder 的输入为：`<BOS> I am`

  - **掩码自注意力层的输入**

    经过 **Output Embedding** 和 **Positional Encoding** 后，假设得到：
    $$
    D_0\approx \begin{bmatrix} 0.1000&1.3000&0.5000&1.2000\\ 1.2415&0.7403&0.1100&1.7000\\ 1.2093&-0.3161&0.7200&1.3998 \end{bmatrix}_{3\times4}
    $$

  - **通过权重矩阵得到 Q、K、V**

    > [!NOTE]
    >
    > 实际模型中，Encoder 与 Decoder 使用各自独立的注意力参数

    为了方便理解，这里只计算一个注意力头，假设权重矩阵为：
    $$
    W_Q= \begin{bmatrix} 1&0\\ 0&1\\ 0&0\\ 0&0 \end{bmatrix},\qquad W_K= \begin{bmatrix} 1&0\\ 0&0\\ 0&1\\ 0&0 \end{bmatrix},\qquad W_V= \begin{bmatrix} 0&0\\ 0&0\\ 1&0\\ 0&1 \end{bmatrix}
    $$
    计算得到：
    $$
    \underbrace{Q}_{3\times2}=D_0W_Q= \begin{bmatrix} 0.1000&1.3000\\ 1.2415&0.7403\\ 1.2093&-0.3161 \end{bmatrix}
    $$

    $$
    \underbrace{K}_{3\times2}=D_0W_K= \begin{bmatrix} 0.1000&0.5000\\ 1.2415&0.1100\\ 1.2093&0.7200 \end{bmatrix}
    $$

    $$
    \underbrace{V}_{3\times2}=D_0W_V= \begin{bmatrix} 0.5000&1.2000\\ 0.1100&1.7000\\ 0.7200&1.3998 \end{bmatrix}
    $$

  - **使用 Query 和 Key 计算注意力得分**
    $$
    \underbrace{S}_{\substack{\text{注意力得分矩阵}\\3\times3}} = \frac{QK^T}{\sqrt{d_k}} \approx \begin{bmatrix} 0.4667&0.1889&0.7474\\ 0.3495&1.1475&1.4385\\ -0.0262&1.0370&0.8731 \end{bmatrix}
    $$
    对应关系：

    | 当前 Token ↓ / 被关注的 Token → | BOS     | I      | am     |
    | ------------------------------- | ------- | ------ | ------ |
    | BOS                             | 0.4667  | 0.1889 | 0.7474 |
    | I                               | 0.3495  | 1.1475 | 1.4385 |
    | am                              | -0.0262 | 1.0370 | 0.8731 |

  - **Mask（掩码）**

    - 构造 **掩码矩阵 $M$**

      由于每个 Token 只能关注自身及之前的 Token，因此我们构造如下掩码矩阵：
      $$
      \underbrace{M}_{\substack{\text{因果掩码矩阵}\\3\times3}} = \begin{bmatrix} 0&-\infty&-\infty\\ 0&0&-\infty\\ 0&0&0 \end{bmatrix}
      $$
      其通用数学表示为：
      $$
      M_{ij}= \begin{cases} 0,&j\leq i\\ -\infty,&j>i \end{cases}
      $$
      其中：

      - \(i\)：当前正在获取信息的 Token 的位置。
      - \(j\)：被关注的 Token 的位置。
      - \(0\)：允许关注，不改变注意力得分。
      - \(-\infty\)：禁止关注，将对应注意力得分变为负无穷。

    - **将掩码矩阵与注意力得分矩阵相加**
      $$
      \begin{aligned} S_{\text{masked}}&=S+M\\[8pt] &\approx \underbrace{ \begin{bmatrix} 0.4667&0.1889&0.7474\\ 0.3495&1.1475&1.4385\\ -0.0262&1.0370&0.8731 \end{bmatrix} }_{\text{原始注意力得分}} + \underbrace{ \begin{bmatrix} 0&-\infty&-\infty\\ 0&0&-\infty\\ 0&0&0 \end{bmatrix} }_{\text{掩码矩阵}} \\[8pt] &\approx \underbrace{ \begin{bmatrix} 0.4667&-\infty&-\infty\\ 0.3495&1.1475&-\infty\\ -0.0262&1.0370&0.8731 \end{bmatrix} }_{\text{掩码后的注意力得分矩阵}} \end{aligned}
      $$

  - **使用 Softmax 得到注意力权重**

    以第一个 Token `<BOS>` 为例，其掩码后的注意力得分为：
    $$
    s_1=\begin{bmatrix}0.4667&-\infty&-\infty\end{bmatrix}
    $$

    - 执行 Softmax：
      $$
      \begin{aligned} a_1&=\operatorname{Softmax}(s_1)\\[6pt] &= \begin{bmatrix} \dfrac{e^{0.4667}}{e^{0.4667}+0+0}& \dfrac{0}{e^{0.4667}+0+0}& \dfrac{0}{e^{0.4667}+0+0} \end{bmatrix}\\[10pt] &=\begin{bmatrix}1&0&0\end{bmatrix} \end{aligned}
      $$
      可以发现，`<BOS>` 对未来两个 Token 的注意力权重都为 0，也就是说这时候模型只能关注到本身即之前预测的结果，这是符合我们预期的。

    - 同理，对注意力得分矩阵的每一行执行 Softmax：
      $$
       \underbrace{A}_{\substack{\text{掩码后的注意力权重矩阵}\\3\times3}} = \operatorname{Softmax}(S+M) \approx \begin{bmatrix} 1&0&0\\ 0.3105&0.6895&0\\ 0.1574&0.4558&0.3869 \end{bmatrix}
      $$
      观察：对比是否有Mask的注意力权重

      - 普通自注意力

        ![无标题](./assets/无标题-1797439311228-9.svg)

      - 掩码自注意力

        ![无标题](./assets/无标题-1797439350457-11.svg)

  - **根据注意力权重融合 Value**

    - 以 `I` 为例，它的注意力权重为：
      $$
      a_2\approx \begin{bmatrix}0.3105&0.6895&0\end{bmatrix}
      $$

    - 对三个 Token 的 Value 进行加权求和：
      $$
      \begin{aligned} z_2&\approx \overbrace{0.3105}^{\text{允许关注}} \underbrace{v_1}_{\text{BOS}} + \overbrace{0.6895}^{\text{允许关注}} \underbrace{v_2}_{\text{I}} + \overbrace{0}^{\text{禁止关注}} \underbrace{v_3}_{\text{am}} \\[10pt] &\approx 0.3105\begin{bmatrix}0.5&1.2\end{bmatrix} + 0.6895\begin{bmatrix}0.11&1.7\end{bmatrix} + 0\begin{bmatrix}0.72&1.3998\end{bmatrix} \\[10pt] &\approx \begin{bmatrix}0.2311&1.5447\end{bmatrix} \end{aligned}
      $$
      此时，`I` 的新特征向量只融合了 `<BOS>` 和 `I` 的信息，没有融合未来 Token `am` 的信息。

    - 对所有 Token 执行上述计算：
      $$
      \underbrace{Z_1}_{3\times2} = \underbrace{A}_{3\times3} \underbrace{V}_{3\times2} \approx \begin{bmatrix} 0.5000&1.2000\\ 0.2311&1.5447\\ 0.4074&1.5051 \end{bmatrix}
      $$
      至此，一个带有掩码的注意力头就完成了计算。



#### 交叉注意力机制（Cross-Attention）

$$
\underbrace{D_1}_{\substack{\text{Decoder 特征矩阵}\\3\times4}},
\underbrace{H_{\text{enc}}}_{\substack{\text{Encoder 最终输出矩阵}\\3\times4}}
\xrightarrow{\text{Multi-Head Cross-Attention}}
\underbrace{C}_{\substack{\text{融合源语言信息后的特征矩阵}\\3\times4}}
$$

至此，我们通过 Masked Multi-Head Self-Attention，使 Decoder 中的每个 Token 融合了自身及之前 Token 的上下文信息。

但是，现在我们看向 Decoder 中的一个 Token，例如 `am`。

这个 Token 虽然已经融合了 `<BOS>`、`I` 和自身的信息，但是**还没有通过注意力机制直接获取待翻译句子** `Je suis étudiant` **的信息**。

那么，Decoder 如何知道接下来应该翻译什么呢？

所以我们引出了 **Cross-Attention（交叉注意力机制）**。

交叉注意力机制融合了Decoder与Encoder的信息：
$$
\begin{aligned} \text{Masked Self-Attention：}\quad& \begin{cases} Q\leftarrow\text{Decoder}\\ K\leftarrow\text{Decoder}\\ V\leftarrow\text{Decoder} \end{cases} \\[14pt] \text{Cross-Attention：}\quad& \begin{cases} Q\leftarrow\text{Decoder}\\ K\leftarrow\text{Encoder}\\ V\leftarrow\text{Encoder} \end{cases} \end{aligned}
$$
![cross_attention.drawio](./assets/cross_attention.drawio.svg)

- **什么是交叉注意力机制？**

  **交叉注意力机制：** 通过计算两个不同序列中的 Token 之间的关联程度，对其中一个序列的 Value 向量进行加权求和，从而使另一个序列中的每个 Token 的特征表示融合相关的上下文信息。

  在 Transformer 的 Decoder 中，交叉注意力机制使**目标语言**中的每个 Token 能够获取**源语言序列**中的上下文信息。

- **为什么需要交叉注意力机制？**

  - 现在我们看向 Decoder 中的一个 Token，例如 `am`。

    此时 `am` 已经通过掩码自注意力机制融合了 `<BOS>`、`I` 和自身的信息。

  - 但是，我们接下来需要预测的是 `a`，而 `a` 的生成不仅需要考虑已经翻译出的内容，还需要考虑源语言 `Je suis étudiant` 中的信息。

  - 因此，我们让 `am` 的 **Query** 与 Encoder 中所有 Token 的 **Key** 进行匹配，再根据匹配程度获取 Encoder 中对应的 **Value** 信息。

    | 符号       | 来源    | 通俗理解                                             |
    | ---------- | ------- | ---------------------------------------------------- |
    | Q（Query） | Decoder | 为了生成下一个 Token，我需要从源语言中查找什么信息？ |
    | K（Key）   | Encoder | 源语言中的每个 Token 可以通过什么特征被匹配？        |
    | V（Value） | Encoder | 源语言中的每个 Token 实际能够提供什么信息？          |

- **交叉注意力机制的数学表示**

  - **交叉注意力机制的输入**

    交叉注意力机制有两个输入矩阵：
    $$
    \underbrace{D_1}_{\substack{\text{Decoder 第一次 Add \& Norm 的输出}\\m\times d_{\text{model}}}}
    $$

    $$
    \underbrace{H_{\text{enc}}}_{\substack{\text{Encoder 最后一层的输出}\\n\times d_{\text{model}}}}
    $$

    

    其中：

    - \(m\)：Decoder 当前输入序列的长度。
    - \(n\)：Encoder 输入序列的长度。
    - \(d_{\text{model}}\)：模型维度。

    注意，Encoder 和 Decoder 的序列长度不一定相同。

  - **通过三个权重矩阵得到 Q、K、V**

    其中 三个模型权重$W$ 是通过模型学习获得的
    $$
    \begin{aligned} \underbrace{Q}_{\text{查询矩阵}}&=\underbrace{D_1}_{\text{Decoder 特征矩阵}}W_Q\\[10pt] \underbrace{K}_{\text{键矩阵}}&=\underbrace{H_{\text{enc}}}_{\text{Encoder 特征矩阵}}W_K\\[10pt] \underbrace{V}_{\text{值矩阵}}&=\underbrace{H_{\text{enc}}}_{\text{Encoder 特征矩阵}}W_V \end{aligned}
    $$
    其中矩阵维度为：
    $$
    \underbrace{Q}_{m\times d_k}
    =
    \underbrace{D_1}_{m\times d_{\text{model}}}
    \underbrace{W_Q}_{d_{\text{model}}\times d_k}
    $$

    $$
    \underbrace{K}_{n\times d_k}
    =
    \underbrace{H_{\text{enc}}}_{n\times d_{\text{model}}}
    \underbrace{W_K}_{d_{\text{model}}\times d_k}
    $$

    $$
    \underbrace{V}_{n\times d_v}
    =
    \underbrace{H_{\text{enc}}}_{n\times d_{\text{model}}}
    \underbrace{W_V}_{d_{\text{model}}\times d_v}
    $$

  - **计算交叉注意力**
    $$
    \operatorname{CrossAttention}(Q,K,V)= \underbrace{ \operatorname{Softmax}\left( \frac{QK^T}{\sqrt{d_k}} \right) }_{\text{交叉注意力权重矩阵 }A} V
    $$
    矩阵维度变化：
    $$
    \underbrace{S}_{m\times n}
    =
    \frac{
    \overbrace{Q}^{m\times d_k}
    \overbrace{K^T}^{d_k\times n}
    }{\sqrt{d_k}}
    $$

    $$
    \underbrace{S}_{m\times n}
    \xrightarrow{\text{Softmax}}
    \underbrace{A}_{m\times n}
    $$

    $$
    \underbrace{C_1}_{\substack{\text{单个交叉注意力头的输出}\\m\times d_v}}
    =
    \underbrace{A}_{m\times n}
    \underbrace{V}_{n\times d_v}
    $$

- **举个例子**

  沿用 `Je suis étudiant` 的翻译任务：

  | 参数                          | 取值               |
  | ----------------------------- | ------------------ |
  | Encoder 输入                  | `Je suis étudiant` |
  | Decoder 当前输入              | `<BOS> I am`       |
  | 期望预测结果                  | `a`                |
  | Encoder 序列长度 \(n\)        | 3                  |
  | Decoder 序列长度 \(m\)        | 3                  |
  | 模型维度 \(d_{\text{model}}\) | 4                  |
  | 注意力头数量 \(h\)            | 2                  |
  | 单个注意力头维度 \(d_k=d_v\)  | 2                  |

  为了方便理解，我们先计算一个交叉注意力头，再扩展为多头交叉注意力。

  - **交叉注意力层的输入**

    1. Encoder 的最终输出矩阵
       $$
       H_{\text{enc}}\approx \begin{bmatrix} -1.1277&1.2961&-0.8033&0.6349\\ -0.8401&0.6886&-1.1093&1.2608\\ 0.3987&-0.8157&-1.0342&1.4512 \end{bmatrix}_{3\times4}
       $$
       将矩阵按照行拆分：

       | Token    | 上下文特征向量                      |
       | -------- | ----------------------------------- |
       | Je       | \([-1.1277,1.2961,-0.8033,0.6349]\) |
       | suis     | \([-0.8401,0.6886,-1.1093,1.2608]\) |
       | étudiant | \([0.3987,-0.8157,-1.0342,1.4512]\) |

       这些向量已经融合了源语言序列中的上下文信息。

    2. Decoder 第一次 Add & Norm 的输出矩阵

       - Decoder 当前的输入序列为：`<BOS> I am`

       - 经过 Output Embedding、Positional Encoding、Masked Multi-Head Self-Attention 和 Add & Norm：
         $$
         \underbrace{D_0}_{3\times4} \xrightarrow{\text{Masked Multi-Head Self-Attention}} \underbrace{Z_{\text{masked}}}_{3\times4} \xrightarrow{\text{Add \& Norm}} \underbrace{D_1}_{3\times4}
         $$
         沿用前面两组教学用注意力权重矩阵，取输出投影矩阵为单位矩阵，并令 LayerNorm 的缩放参数为 1、偏移参数为 0，忽略极小的 \(\epsilon\)，可以计算得到：
         $$
         D_1\approx \begin{bmatrix} -1.0000&1.0000&-1.0000&1.0000\\ -0.5398&0.6724&-1.3406&1.2080\\ -0.0148&-1.2758&-0.2320&1.5226 \end{bmatrix}_{3\times4}
         $$
         将矩阵按照行拆分：

         | Token   | 上下文特征向量                       |
         | ------- | ------------------------------------ |
         | `<BOS>` | \([-1,1,-1,1]\)                      |
         | I       | \([-0.5398,0.6724,-1.3406,1.2080]\)  |
         | am      | \([-0.0148,-1.2758,-0.2320,1.5226]\) |

    3. 现在，我们有了两个特征矩阵：

       - \(H_{\text{enc}}\)：包含源语言的上下文信息。
       - \(D_1\)：包含目标语言当前及之前 Token 的上下文信息。

    > **交叉注意力机制的目的，就是让这两个序列之间进行信息交互，使 Decoder 的特征融合 Encoder 中的信息。**

  - **通过三个权重矩阵得到 Q、K、V**

    为了方便手动计算，假设第一个交叉注意力头的权重矩阵分别为：
    $$
    W_Q= \begin{bmatrix} 1&0\\ 0&1\\ 0&0\\ 0&0 \end{bmatrix},\qquad W_K= \begin{bmatrix} 1&0\\ 0&0\\ 0&1\\ 0&0 \end{bmatrix},\qquad W_V= \begin{bmatrix} 0&0\\ 0&0\\ 1&0\\ 0&1 \end{bmatrix}
    $$

    1. 使用 Decoder 特征矩阵计算 Query
       $$
       \underbrace{Q}_{3\times2} = \underbrace{D_1}_{3\times4} \underbrace{W_Q}_{4\times2} \approx \begin{bmatrix} -1.0000&1.0000\\ -0.5398&0.6724\\ -0.0148&-1.2758 \end{bmatrix}
       $$

    2. 使用 Encoder 特征矩阵计算 Key
       $$
       \underbrace{K}_{3\times2} = \underbrace{H_{\text{enc}}}_{3\times4} \underbrace{W_K}_{4\times2} \approx \begin{bmatrix} -1.1277&-0.8033\\ -0.8401&-1.1093\\ 0.3987&-1.0342 \end{bmatrix}
       $$

    3. 使用 Encoder 特征矩阵计算 Value
       $$
       \underbrace{V}_{3\times2} = \underbrace{H_{\text{enc}}}_{3\times4} \underbrace{W_V}_{4\times2} \approx \begin{bmatrix} -0.8033&0.6349\\ -1.1093&1.2608\\ -1.0342&1.4512 \end{bmatrix}
       $$

    现在我们得到了完整的 Q、K、V 矩阵。

    | 来源    | Token    | Query   | Key     | Value   |
    | ------- | -------- | ------- | ------- | ------- |
    | Decoder | `<BOS>`  | \(q_1\) | —       | —       |
    | Decoder | I        | \(q_2\) | —       | —       |
    | Decoder | am       | \(q_3\) | —       | —       |
    | Encoder | Je       | —       | \(k_1\) | \(v_1\) |
    | Encoder | suis     | —       | \(k_2\) | \(v_2\) |
    | Encoder | étudiant | —       | \(k_3\) | \(v_3\) |

  - **使用 Query 和 Key 计算匹配程度**

    - 我们以 Decoder 中的 `am` 这个 Token 为例，看其如何获取 Encoder 中整个法语句子的上下文信息。

    - 在上面，我们得到了 `am` 的查询向量：
      $$
      \underbrace{q_3}_{\text{am 的 Query}} = \begin{bmatrix}-0.0148&-1.2758\end{bmatrix}
      $$

    - 分别与 Encoder 中三个 Token 的 Key 进行点积运算：
      $$
      \begin{aligned}
      q_3k_1^T&=(-0.0148)(-1.1277)+(-1.2758)(-0.8033)\\
      &\approx1.0415\\[10pt]
      q_3k_2^T&=(-0.0148)(-0.8401)+(-1.2758)(-1.1093)\\
      &\approx1.4277\\[10pt]
      q_3k_3^T&=(-0.0148)(0.3987)+(-1.2758)(-1.0342)\\
      &\approx1.3135
      \end{aligned}
      $$

      其实这个计算可以使用矩阵形式来表达：
      $$
      \underbrace{
      \begin{bmatrix}-0.0148&-1.2758\end{bmatrix}
      }_{\substack{\text{am 的 Query}\\1\times2}}
      \underbrace{
      \begin{bmatrix}
      -1.1277&-0.8401&0.3987\\
      -0.8033&-1.1093&-1.0342
      \end{bmatrix}
      }_{\substack{\text{Encoder 的 Key 矩阵转置}\\2\times3}}
      \approx
      \underbrace{
      \begin{bmatrix}1.0415&1.4277&1.3135\end{bmatrix}
      }_{1\times3}
      $$


    - 再除以缩放因子 \(\sqrt{d_k}=\sqrt{2}\)，得到缩放后的注意力得分：
      $$
      \underbrace{s_3}_{\text{am 的交叉注意力得分}}
      =
      \frac{
      \overbrace{q_3}^{\text{Decoder 中 am 的 Query}}
      \overbrace{K^T}^{\text{Encoder 的 Key 矩阵转置}}
      }{
      \underbrace{\sqrt{d_k}}_{\text{缩放因子}}
      }
      \approx
      \begin{bmatrix}
      \underbrace{0.7365}_{\text{Je}}&
      \underbrace{1.0095}_{\text{suis}}&
      \underbrace{0.9288}_{\text{étudiant}}
      \end{bmatrix}
      $$
    
    - 现在我们得到了 `am` 对源语言中三个 Token 的注意力得分。
    
      | 当前 Token（Decoder） | 被关注的 Token（Encoder） | 注意力得分 |
      | --------------------- | ------------------------- | ---------- |
      | am                    | Je                        | 0.7365     |
      | am                    | suis                      | 1.0095     |
      | am                    | étudiant                  | 0.9288     |
    
      得分越高，表示在当前注意力头中，目标语言 Token 的 Query 与源语言 Token 的 Key 匹配程度越高

  - **使用 Softmax 得到注意力权重**
    $$
    \underbrace{
    \begin{bmatrix}
    0.7365&1.0095&0.9288
    \end{bmatrix}
    }_{\substack{\text{注意力得分 }s_3\\\text{衡量 am 与源语言 Token 的匹配程度}}}
    \xrightarrow{\text{Softmax}}
    \underbrace{
    \begin{bmatrix}
    0.2836&0.3726&0.3437
    \end{bmatrix}
    }_{\substack{\text{注意力权重 }a_3\\\text{决定源语言信息的融合比例}}}
    $$
    那么，我们就得到了 `am` 对 Encoder 中三个 Token 的注意力权重：

    <img src="./assets/image-20261217011822831.png" alt="image-20261217011822831" style="zoom: 67%;" />

  - **根据注意力权重融合 Value**

    > 现在我们已经知道 Decoder 中的 `am` 应该关注 Encoder 中每个 Token 多少，接下来就需要真正获取它们的信息。
    >
    > 而这些信息来自 **Encoder 的 Value 向量**。

    $$
    \begin{aligned} \underbrace{c_3}_{\text{am 的交叉注意力输出}} &\approx \overbrace{0.2836}^{\text{注意力权重}} \underbrace{v_1}_{\text{Je 的 Value}} + \overbrace{0.3726}^{\text{注意力权重}} \underbrace{v_2}_{\text{suis 的 Value}} + \overbrace{0.3437}^{\text{注意力权重}} \underbrace{v_3}_{\text{étudiant 的 Value}} \\[12pt] &\approx 0.2836 \begin{bmatrix}-0.8033&0.6349\end{bmatrix} \\ &\quad+ 0.3726 \begin{bmatrix}-1.1093&1.2608\end{bmatrix} \\ &\quad+ 0.3437 \begin{bmatrix}-1.0342&1.4512\end{bmatrix} \\[12pt] &\approx \underbrace{ \begin{bmatrix}-0.9967&1.1487\end{bmatrix} }_{\text{从源语言中提取的上下文特征向量}} \end{aligned}
    $$

    写成矩阵计算的形式就是：
    $$
    \underbrace{ \begin{bmatrix}0.2836&0.3726&0.3437\end{bmatrix} }_{\substack{\text{am 的注意力权重}\\1\times3}} \underbrace{ \begin{bmatrix} -0.8033&0.6349\\ -1.1093&1.2608\\ -1.0342&1.4512 \end{bmatrix} }_{\substack{\text{Encoder 的 Value 矩阵}\\3\times2}}\approx \underbrace{ \begin{bmatrix}-0.9967&1.1487\end{bmatrix} }_{\substack{\text{am 的交叉注意力输出}\\1\times2}}
    $$
    此时，`am` 通过交叉注意力机制获取了 `Je suis étudiant` 中的相关上下文信息。

    **这就是交叉注意力机制实现 Decoder 与 Encoder 之间信息交互的具体过程。**

  - **对所有 Decoder Token 执行交叉注意力**

    上面的计算仅仅是站在 `am` 这个 Token 的角度来看的。

    实际上，Decoder 中的三个 Token 都会执行相同的计算。

    1. 计算注意力得分矩阵
       $$
       \underbrace{S}_{3\times3} = \frac{QK^T}{\sqrt{d_k}} \approx \begin{bmatrix} 0.2294&-0.1904&-1.0132\\ 0.0485&-0.2068&-0.6439\\ 0.7365&1.0095&0.9288 \end{bmatrix} 
       $$

    2. 使用 Softmax 得到注意力权重矩阵
       $$
       \underbrace{A}_{3\times3} = \operatorname{Softmax}(S) \approx \begin{bmatrix} 0.5139&0.3378&0.1483\\ 0.4395&0.3405&0.2199\\ 0.2836&0.3726&0.3437 \end{bmatrix}
       $$

    3. 根据注意力权重融合 Value
       $$
       \begin{aligned} C_1&=AV\\[8pt] &\approx \underbrace{ \begin{bmatrix} 0.5139&0.3378&0.1483\\ 0.4395&0.3405&0.2199\\ 0.2836&0.3726&0.3437 \end{bmatrix} }_{\substack{\text{注意力权重矩阵}\\3\times3}} \underbrace{ \begin{bmatrix} -0.8033&0.6349\\ -1.1093&1.2608\\ -1.0342&1.4512 \end{bmatrix} }_{\substack{\text{Encoder 的 Value 矩阵}\\3\times2}} \\[10pt] &\approx \underbrace{ \begin{bmatrix} -0.9409&0.9674\\ -0.9583&1.0276\\ -0.9967&1.1487 \end{bmatrix} }_{\substack{\text{第一个交叉注意力头的输出}\\3\times2}} \end{aligned}
       $$

> [!IMPORTANT]
>
> 至此，我们讲完了 **单头交叉注意力机制**。
>
> 但是实际上也存在 **多头交叉注意力机制**，其实相比于**单头交叉注意力机制** ，需要更改的是 模型权值$W_Q,W_k,W_v$ 以从不同方面获取与匹配特征



#### 残差连接与层归一化（Add & Norm）

至此，Decoder 中的每个 Token 已经通过**交叉注意力机制**获取了 Encoder 中的相关上下文信息。

但是，我们还需要通过残差连接，将 Decoder 原本的特征与从 Encoder 中获取的特征相加，再进行层归一化。
$$
\underbrace{D_1}_{\substack{\text{Decoder 原有上下文特征}\\3\times4}} + \underbrace{C}_{\substack{\text{从 Encoder 获取的上下文特征}\\3\times4}} \xrightarrow{\text{Layer Normalization}} \underbrace{D_2}_{\substack{\text{Add \& Norm 输出}\\3\times4}}
$$
数学表示：
$$
D_2=\operatorname{LayerNorm} \left( \underbrace{D_1}_{\text{目标语言上下文特征}} + \underbrace{\operatorname{MultiHeadCrossAttention}(D_1,H_{\text{enc}})}_{\text{从源语言获取的上下文特征}} \right)
$$
沿用前面的 LayerNorm 简化参数，最终计算得到：
$$
D_2\approx \begin{bmatrix} -1.2408&1.3521&-0.6151&0.5038\\ -1.0682&1.3215&-0.8616&0.6084\\ -1.0451&-0.1109&-0.4774&1.6333 \end{bmatrix}_{3\times4}
$$
此时，Decoder 中的每个 Token 的特征既融合了**目标语言中允许访问的上下文信息**，又融合了**源语言中的上下文信息**。

接下来，将矩阵 \(D_2\) 输入 **Feed Forward，对融合后的特征进行进一步的非线性加工**。



#### Feed Forward + Add & Norm

- 前面通过交叉注意力机制以及 Add & Norm，已经得到了：
  \[
  D_2\approx \begin{bmatrix} -1.2408&1.3521&-0.6151&0.5038\\ -1.0682&1.3215&-0.8616&0.6084\\ -1.0451&-0.1109&-0.4774&1.6333 \end{bmatrix}_{3\times4}
  \]

- 接下来，通过 **Feed Forward** 对每个 Token 的特征进行非线性变换：
  \[
  \underbrace{D_2}_{\substack{\text{前馈网络输入矩阵}\\3\times4}}
  \xrightarrow{\substack{\text{Linear 1}\\\text{升维}}}
  \underbrace{U}_{\substack{\text{隐藏层特征矩阵}\\3\times16}}
  \xrightarrow{\substack{\text{ReLU}\\\text{非线性变换}}}
  \underbrace{G}_{\substack{\text{激活后的特征矩阵}\\3\times16}}
  \xrightarrow{\substack{\text{Linear 2}\\\text{降维}}}
  \underbrace{F_D}_{\substack{\text{前馈网络输出矩阵}\\3\times4}}
  \]

- 然后再次进行**残差连接与层归一化**：
  $$
  D_3=\operatorname{LayerNorm}(D_2+\operatorname{FFN}(D_2))
  $$

- 沿用之前 Encoder 中的示例 FFN 权重数值及 LayerNorm 简化参数，可以计算得到：
  \[
  D_3\approx \begin{bmatrix} -1.1604&1.4511&-0.6481&0.3575\\ -0.9857&1.3983&-0.9092&0.4965\\ -1.1728&-0.3054&-0.1090&1.5872 \end{bmatrix}_{3\times4}
  \]
  至此，一个完整的 Decoder Block 就计算完成了。

> 假设 Decoder 只堆叠一层，那么 \(D_3\) 就是 Decoder 主干网络的最终输出。如果堆叠了多层，则还需要继续执行后续 Decoder Block。
>
> **但是，此时我们得到的依然是特征矩阵，而不是预测结果。**



#### Linear（输出线性层）

- **为什么需要 Linear？**

  - 现在我们看向 Decoder 中的 `am` 这个 Token，其最终特征向量为：
    \[
    d_3\approx \begin{bmatrix} -1.1728&-0.3054&-0.1090&1.5872 \end{bmatrix}_{1\times4}
    \]
    这个向量虽然已经融合了源语言与目标语言的上下文信息，但是这四个特征值并不能直接告诉我们下一个 Token 是什么。

    我们需要从目标语言词汇表中选择一个 Token 作为预测结果。

  - 沿用之前的目标语言词汇表：

    | Token ID | Token   |
    | -------- | ------- |
    | 0        | `<BOS>` |
    | 1        | I       |
    | 2        | am      |
    | 3        | a       |
    | 4        | student |
    | 5        | `<EOS>` |

    那么，预测下一个 Token 的问题，实际上就变成了一个**六分类问题**。

  - 因此，我们需要通过 Linear，将每个 Token 的**四维特征向量**转换为**六维分类得分向量**。
    \[
    \underbrace{D_3}_{\substack{\text{Decoder 最终特征矩阵}\\3\times4}} \xrightarrow{\text{Linear}} \underbrace{L}_{\substack{\text{分类得分矩阵（Logits）}\\3\times6}}
    \]

- **Linear 的数学计算**
  \[
  \underbrace{L}_{\substack{\text{分类得分矩阵（Logits）}\\3\times6}}
  =
  \underbrace{D_3}_{\substack{\text{Decoder 最终输出矩阵}\\3\times4}}
  \underbrace{W_L}_{\substack{\text{输出线性层权重矩阵}\\4\times6}}
  +
  \underbrace{b_L}_{\substack{\text{输出线性层偏置向量}\\1\times6}}
  \]
  
  - 为了方便计算，假设输出线性层的**权重矩阵**为：
    $$
    W_L= \begin{bmatrix} 0&0&0&0&1&0\\ 0&1&0&0&0&0\\ 0&0&-1.6&0&0&0\\ 0&0&0&2&0&-1 \end{bmatrix}_{4\times6}
    $$
    假设偏置 \(b_L=0\)。
  
  - 计算得到：
    $$
    L\approx \begin{bmatrix} 0&1.4511&1.0370&0.7150&-1.1604&-0.3575\\ 0&1.3983&1.4547&0.9930&-0.9857&-0.4965\\ 0&-0.3054&0.1745&3.1745&-1.1728&-1.5872 \end{bmatrix}_{3\times6}
    $$
    将矩阵转换为表格：
  
    | 当前 Token | `<BOS>` | I          | am         | a          | student | `<EOS>` |
    | ---------- | ------- | ---------- | ---------- | ---------- | ------- | ------- |
    | `<BOS>`    | 0       | **1.4511** | 1.0370     | 0.7150     | -1.1604 | -0.3575 |
    | I          | 0       | 1.3983     | **1.4547** | 0.9930     | -0.9857 | -0.4965 |
    | am         | 0       | -0.3054    | 0.1745     | **3.1745** | -1.1728 | -1.5872 |
  
    此时，每一行都表示当前位置对下一个 Token 的分类得分。
  
    这里的权重矩阵是为了演示正确预测过程而人为设计的，实际模型中的输出权重是通过训练学习得到的。



## 自监督学习

- **定义**：使用无标注数据用自我监督的方式学习特征表示的方法。其通过构造一个代理任务来实现特征表示学习。
- 代理任务可以是一个预测任务、生成式任务、对比学习任务。代理任务的监督信息来源是从数据本身获得的。
- **举例**：完形填空（BERT）、预测下一个单词（GPT）

> `典型用法`：通过自监督学习完成特征提取器的预训练，然后，在下游任务上进行微调。



## Transformer在NLP的发展

![image-20261217100913562](./assets/image-20261217100913562.png)

前面我们已经学习了完整的 Transformer，包括 Encoder 和 Decoder。但是，后续发展出来的模型，并不一定同时使用 Encoder 和 Decoder，而是根据不同的任务需求，对原始 Transformer 的结构进行调整。

实际上，Transformer有三个发展方向：

```
                    Transformer（2017）
                           │
                 Encoder + Decoder
                           │
          ┌────────────────┼────────────────┐
          ↓                ↓                ↓
     Encoder-Only     Encoder-Decoder   Decoder-Only
     仅使用编码器       编码器+解码器      仅使用解码器
          │                │                │
         BERT             T5               GPT
          │                │                │
      语言理解任务       序列转换任务       文本生成任务
```

| 模型架构        | 代表模型          | 核心能力                 | 典型应用                 |
| --------------- | ----------------- | ------------------------ | ------------------------ |
| Encoder-Only    | BERT              | 双向上下文特征提取       | 文本分类、情感分析       |
| Encoder-Decoder | Transformer、T5   | 输入序列到输出序列的转换 | 机器翻译、文本摘要       |
| Decoder-Only    | GPT、GPT-2、GPT-3 | 自回归生成               | 文本生成、对话、代码生成 |

1. **Transformer**

   核心创新是利用注意力机制代替传统的循环神经网络（RNN），使序列中的 Token 能够并行进行信息交互，并学习长距离依赖关系。

2. **GPT**

   GPT 全称为 **Generative Pre-trained Transformer（生成式预训练 Transformer）**，由 OpenAI 提出。

   GPT 在原始 Transformer 的基础上采用 **Decoder-Only 架构**，并通过预测下一个 Token 进行语言模型预训练。

   需要注意，GPT 并不是直接将原始 Transformer 的 Decoder 拿出来使用，而是去掉了依赖 Encoder 的 **Cross-Attention 模块**。

   ```
          原始 Transformer Decoder           GPT Block
   
            ┌─────────────────┐        ┌─────────────────┐
            │    Add & Norm   │        │    Add & Norm   │
            ├─────────────────┤        ├─────────────────┤
            │  Feed Forward   │        │  Feed Forward   │
            ├─────────────────┤        ├─────────────────┤
            │    Add & Norm   │        │    Add & Norm   │
            ├─────────────────┤        ├─────────────────┤
            │ Cross-Attention │        │                 │
            ├─────────────────┤        │                 │
            │    Add & Norm   │        │                 │
            ├─────────────────┤        ├─────────────────┤
            │ Masked Attention│        │ Masked Attention│
            └─────────────────┘        └─────────────────┘
   ```

   GPT 将用户输入的内容和已经生成的内容放在同一个序列中，通过 Masked Self-Attention 获取上下文信息。

   例如：

   ```
   输入：请将 Je suis étudiant 翻译为英语：
   
   第一次预测：I
   第二次预测：am
   第三次预测：a
   第四次预测：student
   ```

   其核心仍然是我们之前学习的**自回归生成（Autoregressive Generation）**。

3. **BERT**

   - BERT 全称为 **Bidirectional Encoder Representations from Transformers（基于 Transformer 的双向编码器表示）**，由 Google 提出。

   - BERT 采用 Encoder-Only 架构，利用双向自注意力学习文本的上下文特征。

   - BERT 的重要预训练方式是 **Masked Language Modeling（MLM，掩码语言模型）**。

     

   - **例如**

     - **句子级任务**：**情感分析**

       假设我们希望判断下面这句话是正面评价还是负面评价：`I love this movie`

       - BERT 的输入

         在序列开头添加 `[CLS]`，在序列末尾添加 `[SEP]`：

         ```
         [CLS] I love this movie [SEP]
         ```

       - BERT 的输出
         $$
          \underbrace{H}_{6\times768} = \begin{bmatrix} h_{\text{[CLS]}}\\ h_{\text{I}}\\ h_{\text{love}}\\ h_{\text{this}}\\ h_{\text{movie}}\\ h_{\text{[SEP]}} \end{bmatrix}
         $$
         因为 `[CLS]` 可以通过双向自注意力获取整个句子的信息，因此可以通过训练，使其特征向量适合用于整句分类。

       - 取出 `[CLS]` 特征向量
         \[
         h_{\text{[CLS]}}\in\mathbb{R}^{768}
         \]
         假设情感分析只有两个类别：

         | 类别 ID | 类别                 |
         | ------- | -------------------- |
         | 0       | 正面评价（Positive） |
         | 1       | 负面评价（Negative） |

         通过线性分类器：
         \[
         \underbrace{L}_{\substack{\text{分类得分向量}\\1\times2}} = \underbrace{h_{\text{[CLS]}}}_{\substack{\text{句子特征向量}\\1\times768}} \underbrace{W}_{\substack{\text{分类权重矩阵}\\768\times2}} + \underbrace{b}_{1\times2}
         \]
         假设得到分类得分：
         \[
         L=\begin{bmatrix}3&0\end{bmatrix}
         \]
         经过 Softmax：
         \[
         P=\operatorname{Softmax}(L)\approx \begin{bmatrix} \underbrace{0.9526}_{\text{正面评价}}& \underbrace{0.0474}_{\text{负面评价}} \end{bmatrix}
         \]
         最终预测结果：**正面评价（Positive）**。

     - **Token 级任务：命名实体识别**

       命名实体识别的目的是识别文本中的人名、地名、组织名称等实体。

       - 假设输入：

         ```
         Alice lives in Paris
         ```

         我们希望识别出：

         - `Alice`：人名。
         - `Paris`：地名。
         - `lives`、`in`：非命名实体。

       - 定义标签类别

         为了方便理解，假设只有三个标签：

         | 标签  | 含义           |
         | ----- | -------------- |
         | B-PER | 人名实体的开始 |
         | B-LOC | 地名实体的开始 |
         | O     | 不属于命名实体 |

       - 对每个 Token 进行分类

         取出四个 Token 的特征向量：
         \[
         \underbrace{H_{\text{token}}}_{4\times768} = \begin{bmatrix} h_{\text{Alice}}\\ h_{\text{lives}}\\ h_{\text{in}}\\ h_{\text{Paris}} \end{bmatrix}
         \]
         使用同一个线性分类器：
         \[
         \underbrace{L}_{\substack{\text{标签分类得分矩阵}\\4\times3}} = \underbrace{H_{\text{token}}}_{4\times768} \underbrace{W}_{768\times3} + \underbrace{b}_{1\times3}
         \]
         **注意：每个 Token 独立进行分类，但是共享同一组权重参数 \(W、b\)。**

         经过 Softmax，假设得到：
         \[
         P= \begin{bmatrix} 0.98&0.01&0.01\\ 0.02&0.01&0.97\\ 0.01&0.01&0.98\\ 0.02&0.96&0.02 \end{bmatrix}_{4\times3}
         \]
         对应的预测概率：

         | Token | B-PER（人名） | B-LOC（地名） | O（非实体） | 预测结果 |
         | ----- | ------------- | ------------- | ----------- | -------- |
         | Alice | **0.98**      | 0.01          | 0.01        | B-PER    |
         | lives | 0.02          | 0.01          | **0.97**    | O        |
         | in    | 0.01          | 0.01          | **0.98**    | O        |
         | Paris | 0.02          | **0.96**      | 0.02        | B-LOC    |

         最终识别结果：
         \[
         \underbrace{\text{Alice}}_{\text{人名}} \quad \text{lives in} \quad \underbrace{\text{Paris}}_{\text{地名}}
         \]

     - MASK预测：

       将输入中的某个 Token 替换为 `[MASK]`：
       $$
       \text{I am a [MASK]} \xrightarrow{\text{BERT}} \text{student}
       $$
       BERT 可以同时利用被掩盖位置左侧和右侧的 Token 信息进行预测。




# Non-Local

传统卷积操作主要在局部区域进行信息交互。如果想要捕获距离较远的两个位置之间的关联关系，通常需要堆叠多层卷积网络，逐步扩大感受野。

那么，我们能不能让特征图中的每个位置直接获取其他所有位置的信息呢？

所以我们引出了 **Non-Local（非局部模块）**。

**Non-Local 模块的工作是：计算特征图中不同空间或时空位置之间的关联程度，根据关联程度对各个位置的特征进行加权求和，使每个位置的特征融合全局上下文信息。**

整体数学表示：
$$
\underbrace{Z}_{\text{最终输出}} = \underbrace{X_{\text{flat}}}_{\text{原始特征}} + \underbrace{ \operatorname{Softmax} \left( \underbrace{\Theta\Phi^T}_{\text{计算位置之间的关联}} \right) G W_z }_{\text{全局上下文信息融合}}
$$
整体维度变化：
$$
 \underbrace{X}_{\substack{\text{输入特征张量}\\T\times H\times W\times1024}} \xrightarrow{\text{Non-Local Block}} \underbrace{Z}_{\substack{\text{全局上下文特征张量}\\T\times H\times W\times1024}}
$$


##  为什么需要 Non-Local 模块？

### 传统卷积操作存在什么问题？

- 卷积具有**局部性**：

  - 假设我们使用一个 \(3\times3\) 的卷积核对图像进行特征提取，那么当前中心位置只能直接获取周围 \(3\times3\) 区域的信息。

  - 假设图像中存在两个距离很远、但是语义上密切相关的位置，例如一个人的头部和脚部。

    如果我们希望头部位置的特征能够获取脚部位置的信息，那么普通的小卷积核通常需要通过**堆叠多层卷积网络**，逐步**扩大感受野**，才能实现**远距离的信息传递**。

  > [!NOTE]
  >
  > 卷积并不是无法捕获长距离依赖，而是普通局部卷积难以在单次操作中直接建立远距离位置之间的关联。

- 卷积的局部性会带来什么问题呢？



### Non-Local 如何解决这个问题？

Non-Local 模块不再仅仅关注当前位置附近的信息，而是**允许当前位置直接获取整个特征图中其他位置的信息**。

![non_local_interaction.drawio](./assets/non_local_interaction.drawio.svg)



## Non-Local的模块框架

![non_local_block.drawio](./assets/non_local_block.drawio.svg)

1. **Non-Local 模块的输入**

   输入为 **一个视频**经过**卷积网络**提取后得到的**特征张量**：
   $$
   \underbrace{X}_{T\times H\times W\times C}
   $$
   其中：

   - $T$：时间维度（视频特征的时间位置数量）
   - $H$：特征图的高度
   - $W$：特征图的宽度
   - \(C\)：特征通道数量（由前面的卷积网络决定），在该例子中假设是1024

2. **通过三个 \(1\times1\times1\) 卷积得到 \(\theta、\phi、g\)**

   
   $$
   \begin{aligned} \theta(X)&=\operatorname{Conv}_{1\times1\times1}^{\theta}(X)\\ \phi(X)&=\operatorname{Conv}_{1\times1\times1}^{\phi}(X)\\ g(X)&=\operatorname{Conv}_{1\times1\times1}^{g}(X) \end{aligned}
   $$
   其中：

   - \(\theta(X)\)：生成用于查询的特征
   - \(\phi(X)\)：生成用于匹配的特征
   - \(g(X)\)：生成用于信息融合的特征

   经过三个卷积之后：
   $$
   \underbrace{X}_{T\times H\times W\times1024}
   \xrightarrow{\substack{
   \text{三组独立的卷积核}\\
   \text{每组包含512个卷积核}\\
   \text{单个卷积核维度为 }1\times1\times1\times1024
   }}
   \begin{cases}
   \underbrace{\theta(X)}_{T\times H\times W\times512}\\[8pt]
   \underbrace{\phi(X)}_{T\times H\times W\times512}\\[8pt]
   \underbrace{g(X)}_{T\times H\times W\times512}
   \end{cases}
   $$
   这里 **每组卷积核都是512个**，将通道数量从 1024 降低到 512，是为了减少后续注意力计算的开销。

3. **Reshape（调整张量形状）**

   为了方便执行矩阵乘法，需要将时间维度和空间维度合并：
   $$
    N=T\times H\times W
   $$
   例如：
   $$
   \underbrace{\theta(X)}_{T\times H\times W\times512} \xrightarrow{\text{Reshape}} \underbrace{\Theta}_{THW\times512}
   $$
   因此，三个特征张量分别转换为：
   $$
   \begin{aligned} \underbrace{\Theta}_{THW\times512}&\longleftrightarrow Q\\ \underbrace{\Phi}_{THW\times512}&\longleftrightarrow K\\ \underbrace{G}_{THW\times512}&\longleftrightarrow V \end{aligned}
   $$

4. **计算不同位置之间的关联程度**

   - 将 \(\Theta\) 与 \(\Phi^T\) 相乘：
     $$
     \underbrace{S}_{\substack{\text{注意力得分矩阵}\\THW\times THW}} = \underbrace{\Theta}_{THW\times512} \underbrace{\Phi^T}_{512\times THW}
     $$
     这与 Transformer 中的 \(QK^T\) 完全对应。

   - 假设共有 196 个时空位置：
     $$
     \underbrace{\Theta}_{196\times512} \underbrace{\Phi^T}_{512\times196} = \underbrace{S}_{196\times196}
     $$
     矩阵中的每一个元素 \(s_{ij}\)，表示位置 \(i\) 与位置 \(j\) 的匹配得分。
     $$
      S= \begin{bmatrix} s_{11}&s_{12}&\cdots&s_{1N}\\ s_{21}&s_{22}&\cdots&s_{2N}\\ \vdots&\vdots&\ddots&\vdots\\ s_{N1}&s_{N2}&\cdots&s_{NN} \end{bmatrix}
     $$

5. **使用 Softmax 得到注意力权重**

   对注意力得分矩阵的每一行执行 Softmax：
   $$
   \underbrace{A}_{\substack{\text{注意力权重矩阵}\\THW\times THW}} = \operatorname{Softmax} \left( \underbrace{\Theta\Phi^T}_{\text{注意力得分矩阵}} \right)
   $$
   此时，每一行表示当前位置应该从其他各个位置获取多少信息。

6. **根据注意力权重融合特征**
   $$
   \underbrace{Y}_{\substack{\text{全局上下文特征矩阵}\\THW\times512}} = \underbrace{A}_{\substack{\text{注意力权重矩阵}\\THW\times THW}} \underbrace{G}_{\substack{\text{待融合的特征矩阵}\\THW\times512}}
   $$
   对于单个位置 \(i\)：
   $$
   \underbrace{y_i}_{\text{位置 }i\text{ 的上下文特征}} = \sum_{j=1}^{N} \underbrace{a_{ij}}_{\text{注意力权重}} \underbrace{g(x_j)}_{\text{位置 }j\text{ 的特征}}
   $$
   **至此，每个时空位置的特征都可以融合整个视频特征图中的相关信息。**

7. **恢复原始通道维度**

   首先进行 Reshape，将合并后的时空维度 $THW$ 重新拆分为时间维度 $T$、高度维度 $H$ 和宽度维度 $W$：

   $$
   \underbrace{Y}_{THW\times512}
   \xrightarrow{\text{Reshape}}
   \underbrace{\widetilde Y}_{T\times H\times W\times512}
   $$

   然后，使用 1024 个卷积核进行 3D 卷积，每个卷积核的完整维度为 $1\times1\times1\times512$，卷积步长为 1：

   $$
   \underbrace{\widetilde Y}_{T\times H\times W\times512}
   \xrightarrow{\substack{
   \text{1024 个卷积核}\\
   \text{单个卷积核维度为 }1\times1\times1\times512
   }}
   \underbrace{O}_{T\times H\times W\times1024}
   $$

   整个卷积层的权重张量为：

   $$
   W_z\in\mathbb R^{
   \underbrace{1}_{\text{时间}}
   \times
   \underbrace{1}_{\text{高度}}
   \times
   \underbrace{1}_{\text{宽度}}
   \times
   \underbrace{512}_{\text{输入通道}}
   \times
   \underbrace{1024}_{\text{输出通道}}
   }
   $$

   由于每个卷积核覆盖全部 512 个输入通道，并产生一个输出通道，因此使用 1024 个卷积核，可以将特征通道数量从 512 恢复为 1024，同时保持时间维度和空间维度不变。

   这个操作与 Transformer 中的输出线性变换 $W^O$ 类似。

   其作用是**对每个时空位置的特征进行重新线性组合**，并**恢复原始通道数量**，使输出特征张量与原始输入特征张量具有相同的形状，以便后续进行**残差连接**。

8. **残差连接（Residual Connection）**
   $$
   \underbrace{Z}_{\substack{\text{Non-Local 模块输出}\\T\times H\times W\times1024}} = \underbrace{X}_{\substack{\text{原始特征}\\T\times H\times W\times1024}} + \underbrace{O}_{\substack{\text{全局上下文特征}\\T\times H\times W\times1024}}
   $$
   与之前学习的 Transformer 残差连接思想相同。



# Vit（Vision Transformer）

前面我们学习了 Transformer 在自然语言处理（NLP）中的应用，其核心思想是让不同 Token 之间进行信息交互，从而提取上下文特征。

那么，**能不能将一张图像也转换为多个 Token，然后使用 Transformer 进行特征提取呢？**

所以我们引出了 **Vision Transformer（ViT）**。

## ViT 的整体计算过程

![vit_overview.drawio](./assets/vit_overview.drawio.svg)

## Vit的模块框架（解释部分）

1. **Image Patches（图像分块） 与  Flatten Patches（图像块展平）**

   在 NLP 中，我们通过分词器将一个句子拆分为多个 Token。

   但是图像没有单词的概念，因此 ViT 将一张图像划分为多个大小相同的图像块（Patch）。

   ![image-20261217122952022](./assets/image-20261217122952022.png)

   > [!IMPORTANT]
   >
   > **在 ViT 中，每个 图像块（Patch） 可以看作一个 Token。**

   例如，假设输入一张 RGB 图像：\[ X\in\mathbb{R}^{224\times224\times3} \]

   - 使用 \(16\times16\) 大小的图像块进行划分：
     $$
     \underbrace{N}_{\text{Patch 数量}} = \frac{224}{16}\times\frac{224}{16} =196
     $$

   - 每个 Patch 展平后的向量维度为：\[ 16\times16\times3=768 \]

   最终得到：
   $$
   \underbrace{X}_{\substack{\text{原始图像}\\224\times224\times3}} \xrightarrow{\text{Patch 划分与展平}} \underbrace{X_P}_{\substack{\text{图像块特征矩阵}\\196\times768}}
   $$

2. **Patch Embedding（图像块嵌入）**

   与 NLP 中的 Embedding 类似，通过一个可学习的线性变换，将每个图像块映射到模型维度 \(d_{\text{model}}\)。
   $$
   \underbrace{E}_{\substack{\text{图像块嵌入矩阵}\\196\times d_{\text{model}}}}
   =
   \underbrace{X_P}_{\substack{\text{图像块展平矩阵}\\196\times768}}
   \underbrace{W_E}_{\substack{\text{可学习的嵌入权重矩阵}\\768\times d_{\text{model}}}}
   +
   \underbrace{b_E}_{\substack{\text{可学习的偏置向量}\\1\times d_{\text{model}}}}
   $$
   区别在于：

   | NLP Transformer         | Vision Transformer      |
   | ----------------------- | ----------------------- |
   | 输入单词的 One-Hot 表示 | 输入图像块的像素向量    |
   | Token Embedding         | Patch Embedding         |
   | 得到文本 Token 特征向量 | 得到图像 Token 特征向量 |

3. **添加 [CLS] Token 和位置编码**

   - **[CLS] Token（Classification Token，分类标记）**

     > [!NOTE] 
     >
     > **[CLS]**：本质上是一个维度为 $d_{\text{model}}$ 的可学习特征向量，它不是由任何一个图像块映射得到的，而是作为模型的可学习参数，在训练过程中不断更新。它的作用是通过 Transformer Encoder 中的**多头自注意力机制**，不断**聚合各个图像块的特征信息**，最终形成用于图像分类的**全局特征表示**。

     - 与之前学习的 BERT 类似，ViT 也会在序列的最前面添加一个可学习的 `[CLS]` Token。

       ```
       原始 Patch 序列：
              Patch1  Patch2  Patch3 ... Patch196
       
       添加 [CLS] 后：
       [CLS]  Patch1  Patch2  Patch3 ... Patch196
       ```

     - 在数学上，将 `[CLS]` Token 与图像块嵌入矩阵 $E$ 沿序列维度进行拼接：
       $$
       \underbrace{E_{\text{cls}}}_{\substack{\text{拼接后的嵌入矩阵}\\197\times d_{\text{model}}}}
       =
       \begin{bmatrix}
       \underbrace{x_{\text{cls}}}_{\substack{\text{可学习的分类向量}\\1\times d_{\text{model}}}}\\[8pt]
       \underbrace{E}_{\substack{\text{图像块嵌入矩阵}\\196\times d_{\text{model}}}}
       \end{bmatrix}
       $$

       此时，Token 的数量由 196 增加到 197，但每个 Token 的特征维度仍然为 $d_{\text{model}}$。

   - **位置编码（Position Embedding）**

     然后为每个 Token 添加位置编码，使模型能够获得各个图像块的位置信息。
     $$
     \underbrace{H_0}_{\substack{\text{Encoder 输入矩阵}\\197\times d_{\text{model}}}} = \underbrace{ \begin{bmatrix} x_{\text{[CLS]}}\\ E \end{bmatrix} }_{\substack{\text{图像 Token 特征矩阵}\\197\times d_{\text{model}}}} + \underbrace{P}_{\substack{\text{位置编码矩阵}\\197\times d_{\text{model}}}}
     $$

4. **Transformer Encoder（特征提取）**

   接下来，将特征矩阵 \(H_0\) 输入多层 Transformer Encoder。

   通过多头自注意力机制，让不同图像块之间进行信息交互；通过 MLP（前馈网络），对每个图像块的特征进行进一步的非线性加工。

5. **MLP Head（分类网络）**

   -  `[CLS]` 通过**多层自注意力机制**，可以融合各个图像块的信息，因此能够**学习适合整张图像分类的特征表示**。

     所以 `ViT` 取出 Encoder 最终输出的 `[CLS]` 特征向量，用于整个图像的分类。

   - 假设分类类别为 Bird、Ball、Car，模型输出：
     $$
     q= \begin{bmatrix} \underbrace{0.05}_{\text{Bird}}& \underbrace{0.05}_{\text{Ball}}& \underbrace{0.90}_{\text{Car}} \end{bmatrix}
     $$
     则预测结果为 Car（汽车）。这里的概率仅为示例。



# MAE（Masked Autoencoder，掩码自编码器）

前面我们学习了 ViT，它将图像划分为多个 Patch，然后通过 Transformer Encoder 提取图像的特征。

那么，如果我们将图像中的一部分 Patch 遮盖起来，让模型根据剩余的 Patch 恢复完整的图像，是否能够让模型学习到更好的图像特征呢？

所以我们引出了 **MAE（掩码自编码器）**。

MAE 的核心思想与 BERT 中的 MLM（掩码语言模型）非常相似，只不过 **BERT 恢复的是被遮盖的文本 Token**，而 **MAE 恢复的是被遮盖的图像 Patch**。

##  MAE 的整体计算过程

![mae_replicated.drawio](./assets/mae_replicated.drawio.svg)



## MAE的目的

**MAE 的最终目的并不是修复图像，而是通过图像重建任务，让 Encoder 学习更好的视觉特征。**

例如，图片中只保留了火烈鸟的部分头部、颈部和身体。如果模型想要恢复被遮盖的区域，就需要学习图像中的形状、颜色、纹理、空间关系以及物体的结构等信息。

完成预训练之后，通常可以丢弃 Decoder，保留 Encoder，用于后续的视觉任务。

```
             MAE 预训练
                  ↓
          预训练好的 Encoder
                  ↓
       ┌──────────┼──────────┐
       ↓          ↓          ↓
    图像分类    目标检测    图像分割
```



## MAE的模块框架（解释部分）

1. **Mask（随机遮盖图像块）**

   假设输入一张 \(224\times224\times3\) 的 RGB 图像，使用 \(16\times16\) 的 Patch 进行划分：
   $$
   N=\frac{224}{16}\times\frac{224}{16}=196
   $$
   假设采用 MAE 中常用的 75% 掩码比例：
   $$
   \begin{aligned} \text{可见 Patch 数量}&=196\times25\%=49\\ \text{遮盖 Patch 数量}&=196\times75\%=147 \end{aligned}
   $$

2.  **Encoder（编码器）**

   > **MAE 的 Encoder 只接收可见的 Patch，不接收被遮盖的 Patch。**

   假设模型维度为 768，暂时不考虑 `[CLS]` Token：
   $$
   \underbrace{X_{\text{visible}}}_{\substack{\text{可见 Patch 特征矩阵}\\49\times768}} \xrightarrow{\text{Transformer Encoder}} \underbrace{H_{\text{enc}}}_{\substack{\text{上下文特征矩阵}\\49\times768}}
   $$
   通过多头自注意力机制，让可见的 Patch 之间进行信息交互，从而提取图像的上下文特征。

   由于 Encoder 只需要处理 25% 的 Patch，因此也能够降低计算开销。

3. **Decoder（解码器）**

   > **Decoder 的工作是：根据可见 Patch 提供的上下文信息，预测被遮盖 Patch 的像素值。**

   现在我们已经得到了可见 Patch 的上下文特征，但是被遮盖的 Patch 仍然没有对应的特征。

   因此，需要在被遮盖的位置补充可学习的 **Mask Token**，并添加对应的位置编码。

   在上图中，对应的颜色为：

   | 颜色 | 含义                                       |
   | ---- | ------------------------------------------ |
   | 青色 | Encoder 提取的可见 Patch 特征              |
   | 灰色 | 补充的 Mask Token                          |
   | 红色 | Decoder 输出的重建特征（随后映射为像素值） |

4. **损失函数（Loss Function）**

   由于我们在遮盖图像之前，就已经知道完整图像的像素值，因此可以将预测结果与原始图像进行比较。

   MAE 使用**均方误差（MSE）**作为重建损失，并且 **只对被遮盖的 Patch 计算损失**。
   $$
   \mathcal L= \frac{1}{|\mathcal M|} \sum_{i\in\mathcal M} \left\| \underbrace{\hat x_i}_{\text{预测的 Patch}} - \underbrace{x_i}_{\text{真实的 Patch}} \right\|_2^2
   $$
   其中 \(\mathcal M\) 表示被遮盖的 Patch 的索引集合。

   通过反向传播和梯度下降，不断更新模型参数，提高图像重建能力。

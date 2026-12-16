### Transformer中的解码器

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
  \[
  \operatorname{Attention}(Q,K,V)=\operatorname{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
  \]
  掩码自注意力机制只是在其中增加了一个掩码矩阵 \(M\)：
  \[
  \operatorname{Attention}(Q,K,V)= \underbrace{ \operatorname{Softmax}\left( \underbrace{\frac{QK^T}{\sqrt{d_k}}}_{\text{注意力得分矩阵}} + \underbrace{M}_{\text{掩码矩阵}} \right) }_{\text{掩码后的注意力权重矩阵 }A} V
  \]

- **举个例子**

  > 沿用 `Je suis étudiant` 的翻译任务。
  >
  > 假设我们已经生成了 `I am`，接下来需要预测 `a`。
  >
  > 此时 Decoder 的输入为：`<BOS> I am`

  - **掩码自注意力层的输入**

    经过 **Output Embedding** 和 **Positional Encoding** 后，假设得到：
    \[
    D_0\approx \begin{bmatrix} 0.1000&1.3000&0.5000&1.2000\\ 1.2415&0.7403&0.1100&1.7000\\ 1.2093&-0.3161&0.7200&1.3998 \end{bmatrix}_{3\times4}
    \]

  - **通过权重矩阵得到 Q、K、V**

    > [!NOTE]
    >
    > 实际模型中，Encoder 与 Decoder 使用各自独立的注意力参数

    为了方便理解，这里只计算一个注意力头，假设权重矩阵为：
    \[
    W_Q= \begin{bmatrix} 1&0\\ 0&1\\ 0&0\\ 0&0 \end{bmatrix},\qquad W_K= \begin{bmatrix} 1&0\\ 0&0\\ 0&1\\ 0&0 \end{bmatrix},\qquad W_V= \begin{bmatrix} 0&0\\ 0&0\\ 1&0\\ 0&1 \end{bmatrix}
    \]
    计算得到：
    \[
    \underbrace{Q}_{3\times2}=D_0W_Q= \begin{bmatrix} 0.1000&1.3000\\ 1.2415&0.7403\\ 1.2093&-0.3161 \end{bmatrix}
    \]

    \[
    \underbrace{K}_{3\times2}=D_0W_K= \begin{bmatrix} 0.1000&0.5000\\ 1.2415&0.1100\\ 1.2093&0.7200 \end{bmatrix}
    \]

    \[
    \underbrace{V}_{3\times2}=D_0W_V= \begin{bmatrix} 0.5000&1.2000\\ 0.1100&1.7000\\ 0.7200&1.3998 \end{bmatrix}
    \]

  - **使用 Query 和 Key 计算注意力得分**
    \[
    \underbrace{S}_{\substack{\text{注意力得分矩阵}\\3\times3}} = \frac{QK^T}{\sqrt{d_k}} \approx \begin{bmatrix} 0.4667&0.1889&0.7474\\ 0.3495&1.1475&1.4385\\ -0.0262&1.0370&0.8731 \end{bmatrix}
    \]
    对应关系：

    | 当前 Token ↓ / 被关注的 Token → | BOS     | I      | am     |
    | ------------------------------- | ------- | ------ | ------ |
    | BOS                             | 0.4667  | 0.1889 | 0.7474 |
    | I                               | 0.3495  | 1.1475 | 1.4385 |
    | am                              | -0.0262 | 1.0370 | 0.8731 |

  -  **Mask（掩码）**

    - 构造 **掩码矩阵 $M$**

      由于每个 Token 只能关注自身及之前的 Token，因此我们构造如下掩码矩阵：
      \[
      \underbrace{M}_{\substack{\text{因果掩码矩阵}\\3\times3}} = \begin{bmatrix} 0&-\infty&-\infty\\ 0&0&-\infty\\ 0&0&0 \end{bmatrix}
      \]
      其通用数学表示为：
      \[
      M_{ij}= \begin{cases} 0,&j\leq i\\ -\infty,&j>i \end{cases}
      \]
      其中：

      - \(i\)：当前正在获取信息的 Token 的位置。
      - \(j\)：被关注的 Token 的位置。
      - \(0\)：允许关注，不改变注意力得分。
      - \(-\infty\)：禁止关注，将对应注意力得分变为负无穷。

    - **将掩码矩阵与注意力得分矩阵相加**
      \[
      \begin{aligned} S_{\text{masked}}&=S+M\\[8pt] &\approx \underbrace{ \begin{bmatrix} 0.4667&0.1889&0.7474\\ 0.3495&1.1475&1.4385\\ -0.0262&1.0370&0.8731 \end{bmatrix} }_{\text{原始注意力得分}} + \underbrace{ \begin{bmatrix} 0&-\infty&-\infty\\ 0&0&-\infty\\ 0&0&0 \end{bmatrix} }_{\text{掩码矩阵}} \\[8pt] &\approx \underbrace{ \begin{bmatrix} 0.4667&-\infty&-\infty\\ 0.3495&1.1475&-\infty\\ -0.0262&1.0370&0.8731 \end{bmatrix} }_{\text{掩码后的注意力得分矩阵}} \end{aligned}
      \]

  - **使用 Softmax 得到注意力权重**

    以第一个 Token `<BOS>` 为例，其掩码后的注意力得分为：
    \[
    s_1=\begin{bmatrix}0.4667&-\infty&-\infty\end{bmatrix}
    \]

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
      \[
      a_2\approx \begin{bmatrix}0.3105&0.6895&0\end{bmatrix}
      \]

    - 对三个 Token 的 Value 进行加权求和：
      \[
      \begin{aligned} z_2&\approx \overbrace{0.3105}^{\text{允许关注}} \underbrace{v_1}_{\text{BOS}} + \overbrace{0.6895}^{\text{允许关注}} \underbrace{v_2}_{\text{I}} + \overbrace{0}^{\text{禁止关注}} \underbrace{v_3}_{\text{am}} \\[10pt] &\approx 0.3105\begin{bmatrix}0.5&1.2\end{bmatrix} + 0.6895\begin{bmatrix}0.11&1.7\end{bmatrix} + 0\begin{bmatrix}0.72&1.3998\end{bmatrix} \\[10pt] &\approx \begin{bmatrix}0.2311&1.5447\end{bmatrix} \end{aligned}
      \]
      此时，`I` 的新特征向量只融合了 `<BOS>` 和 `I` 的信息，没有融合未来 Token `am` 的信息。

    - 对所有 Token 执行上述计算：
      \[
      \underbrace{Z_1}_{3\times2} = \underbrace{A}_{3\times3} \underbrace{V}_{3\times2} \approx \begin{bmatrix} 0.5000&1.2000\\ 0.2311&1.5447\\ 0.4074&1.5051 \end{bmatrix}
      \]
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

-  **交叉注意力机制的数学表示**

  - **交叉注意力机制的输入**

    交叉注意力机制有两个输入矩阵：
    \[
    \underbrace{D_1}_{\substack{\text{Decoder 第一次 Add \& Norm 的输出}\\m\times d_{\text{model}}}}
    \]

    \[
    \underbrace{H_{\text{enc}}}_{\substack{\text{Encoder 最后一层的输出}\\n\times d_{\text{model}}}}
    \]

    

    其中：

    - \(m\)：Decoder 当前输入序列的长度。
    - \(n\)：Encoder 输入序列的长度。
    - \(d_{\text{model}}\)：模型维度。

    注意，Encoder 和 Decoder 的序列长度不一定相同。

  -  **通过三个权重矩阵得到 Q、K、V**

    其中 三个模型权重$W$ 是通过模型学习获得的
    \[
    \begin{aligned} \underbrace{Q}_{\text{查询矩阵}}&=\underbrace{D_1}_{\text{Decoder 特征矩阵}}W_Q\\[10pt] \underbrace{K}_{\text{键矩阵}}&=\underbrace{H_{\text{enc}}}_{\text{Encoder 特征矩阵}}W_K\\[10pt] \underbrace{V}_{\text{值矩阵}}&=\underbrace{H_{\text{enc}}}_{\text{Encoder 特征矩阵}}W_V \end{aligned}
    \]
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
    \[
    \operatorname{CrossAttention}(Q,K,V)= \underbrace{ \operatorname{Softmax}\left( \frac{QK^T}{\sqrt{d_k}} \right) }_{\text{交叉注意力权重矩阵 }A} V
    \]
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
       \[
       H_{\text{enc}}\approx \begin{bmatrix} -1.1277&1.2961&-0.8033&0.6349\\ -0.8401&0.6886&-1.1093&1.2608\\ 0.3987&-0.8157&-1.0342&1.4512 \end{bmatrix}_{3\times4}
       \]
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
         \[
         \underbrace{D_0}_{3\times4} \xrightarrow{\text{Masked Multi-Head Self-Attention}} \underbrace{Z_{\text{masked}}}_{3\times4} \xrightarrow{\text{Add \& Norm}} \underbrace{D_1}_{3\times4}
         \]
         沿用前面两组教学用注意力权重矩阵，取输出投影矩阵为单位矩阵，并令 LayerNorm 的缩放参数为 1、偏移参数为 0，忽略极小的 \(\epsilon\)，可以计算得到：
         \[
         D_1\approx \begin{bmatrix} -1.0000&1.0000&-1.0000&1.0000\\ -0.5398&0.6724&-1.3406&1.2080\\ -0.0148&-1.2758&-0.2320&1.5226 \end{bmatrix}_{3\times4}
         \]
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
    \[
    W_Q= \begin{bmatrix} 1&0\\ 0&1\\ 0&0\\ 0&0 \end{bmatrix},\qquad W_K= \begin{bmatrix} 1&0\\ 0&0\\ 0&1\\ 0&0 \end{bmatrix},\qquad W_V= \begin{bmatrix} 0&0\\ 0&0\\ 1&0\\ 0&1 \end{bmatrix}
    \]

    1. 使用 Decoder 特征矩阵计算 Query
       $$
       \underbrace{Q}_{3\times2} = \underbrace{D_1}_{3\times4} \underbrace{W_Q}_{4\times2} \approx \begin{bmatrix} -1.0000&1.0000\\ -0.5398&0.6724\\ -0.0148&-1.2758 \end{bmatrix}
       $$

    2.  使用 Encoder 特征矩阵计算 Key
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
      \[
      \underbrace{q_3}_{\text{am 的 Query}} = \begin{bmatrix}-0.0148&-1.2758\end{bmatrix}
      \]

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

  -  **使用 Softmax 得到注意力权重**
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

    \[
    \begin{aligned} \underbrace{c_3}_{\text{am 的交叉注意力输出}} &\approx \overbrace{0.2836}^{\text{注意力权重}} \underbrace{v_1}_{\text{Je 的 Value}} + \overbrace{0.3726}^{\text{注意力权重}} \underbrace{v_2}_{\text{suis 的 Value}} + \overbrace{0.3437}^{\text{注意力权重}} \underbrace{v_3}_{\text{étudiant 的 Value}} \\[12pt] &\approx 0.2836 \begin{bmatrix}-0.8033&0.6349\end{bmatrix} \\ &\quad+ 0.3726 \begin{bmatrix}-1.1093&1.2608\end{bmatrix} \\ &\quad+ 0.3437 \begin{bmatrix}-1.0342&1.4512\end{bmatrix} \\[12pt] &\approx \underbrace{ \begin{bmatrix}-0.9967&1.1487\end{bmatrix} }_{\text{从源语言中提取的上下文特征向量}} \end{aligned}
    \]

    写成矩阵计算的形式就是：
    \[
    \underbrace{ \begin{bmatrix}0.2836&0.3726&0.3437\end{bmatrix} }_{\substack{\text{am 的注意力权重}\\1\times3}} \underbrace{ \begin{bmatrix} -0.8033&0.6349\\ -1.1093&1.2608\\ -1.0342&1.4512 \end{bmatrix} }_{\substack{\text{Encoder 的 Value 矩阵}\\3\times2}}\approx \underbrace{ \begin{bmatrix}-0.9967&1.1487\end{bmatrix} }_{\substack{\text{am 的交叉注意力输出}\\1\times2}}
    \]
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

    3.  根据注意力权重融合 Value
       \[
       \begin{aligned} C_1&=AV\\[8pt] &\approx \underbrace{ \begin{bmatrix} 0.5139&0.3378&0.1483\\ 0.4395&0.3405&0.2199\\ 0.2836&0.3726&0.3437 \end{bmatrix} }_{\substack{\text{注意力权重矩阵}\\3\times3}} \underbrace{ \begin{bmatrix} -0.8033&0.6349\\ -1.1093&1.2608\\ -1.0342&1.4512 \end{bmatrix} }_{\substack{\text{Encoder 的 Value 矩阵}\\3\times2}} \\[10pt] &\approx \underbrace{ \begin{bmatrix} -0.9409&0.9674\\ -0.9583&1.0276\\ -0.9967&1.1487 \end{bmatrix} }_{\substack{\text{第一个交叉注意力头的输出}\\3\times2}} \end{aligned}
       \]

> [!IMPORTANT]
>
> 至此，我们讲完了 **单头交叉注意力机制**。
>
> 但是实际上也存在 **多头交叉注意力机制**，其实相比于**单头交叉注意力机制** ，需要更改的是 模型权值$W_Q,W_k,W_v$ 以从不同方面获取与匹配特征



#### 残差连接与层归一化（Add & Norm）

至此，Decoder 中的每个 Token 已经通过**交叉注意力机制**获取了 Encoder 中的相关上下文信息。

但是，我们还需要通过残差连接，将 Decoder 原本的特征与从 Encoder 中获取的特征相加，再进行层归一化。
\[
\underbrace{D_1}_{\substack{\text{Decoder 原有上下文特征}\\3\times4}} + \underbrace{C}_{\substack{\text{从 Encoder 获取的上下文特征}\\3\times4}} \xrightarrow{\text{Layer Normalization}} \underbrace{D_2}_{\substack{\text{Add \& Norm 输出}\\3\times4}}
\]
数学表示：
\[
D_2=\operatorname{LayerNorm} \left( \underbrace{D_1}_{\text{目标语言上下文特征}} + \underbrace{\operatorname{MultiHeadCrossAttention}(D_1,H_{\text{enc}})}_{\text{从源语言获取的上下文特征}} \right)
\]
沿用前面的 LayerNorm 简化参数，最终计算得到：
\[
D_2\approx \begin{bmatrix} -1.2408&1.3521&-0.6151&0.5038\\ -1.0682&1.3215&-0.8616&0.6084\\ -1.0451&-0.1109&-0.4774&1.6333 \end{bmatrix}_{3\times4}
\]
此时，Decoder 中的每个 Token 的特征既融合了目标语言中允许访问的上下文信息，又融合了源语言中的上下文信息。

接下来，将矩阵 \(D_2\) 输入 **Feed Forward，对融合后的特征进行进一步的非线性加工**。






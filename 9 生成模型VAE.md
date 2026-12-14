# 有监督学习 vs 无监督学习
## 有监督学习（Supervised Learning）

### 基本思想

给模型提供大量样本及其对应的正确答案，让模型通过学习样本与正确答案之间的关系，获得对未知样本进行预测的能力。

所谓的「监督」，就是通过已知的正确答案来指导模型学习。

### 数据形式

$$
D=\{(x_1,y_1),(x_2,y_2),\ldots,(x_N,y_N)\}
$$

其中：

- $x_i$：第 $i$ 个输入样本（Input）
- $y_i$：第 $i$ 个样本对应的标签或目标值（Label / Target）
- $N$：样本数量

每个样本都有对应的正确答案。

### 学习目标

学习从输入 $x$ 到输出 $y$ 的映射关系：

$$
f_\theta:x\rightarrow y
$$

其中：

- $f_\theta$：模型所表示的映射函数
- $\theta$：模型中需要学习的参数
- $\hat{y}=f_\theta(x)$：模型预测的结果
- $y$：真实的结果

通过不断调整模型参数 $\theta$，使预测结果 $\hat{y}$ 尽可能接近真实结果 $y$，并希望模型能够对未见过的样本作出正确预测。

### 学习过程

1. 将样本 $x$ 输入模型。
2. 模型输出预测结果 $\hat{y}$。
3. 通过损失函数计算预测结果 $\hat{y}$ 与真实结果 $y$ 之间的差异。
4. 根据损失调整模型参数 $\theta$。
5. 重复上述过程，使模型逐渐学会输入与输出之间的映射关系。

### 具体例子：猫狗图像分类

| 输入样本 $x$ | 标签 $y$ |
|---|---|
| 猫的图片 | 猫 |
| 狗的图片 | 狗 |
| 猫的图片 | 猫 |
| 狗的图片 | 狗 |

训练时，模型不仅能够看到图片，还知道每张图片对应的正确类别。

通过大量训练，模型逐渐学习哪些图像特征与猫相关，哪些图像特征与狗相关。

训练完成后，给模型一张从未见过的图片，模型便可以预测它属于猫还是狗。

### 常见任务

| 任务 | 输入 $x$ | 标签或目标 $y$ |
|---|---|---|
| 分类 | 图像 | 图像所属类别 |
| 回归 | 房屋的各项属性 | 房屋价格 |
| 目标检测 | 图像 | 目标类别及边界框 |
| 语义分割 | 图像 | 每个像素所属的类别 |
| 姿态估计 | 人体图像 | 人体关键点坐标 |



## 无监督学习（Unsupervised Learning）

### 基本思想

只给模型提供大量样本，而不提供对应的正确答案，让模型根据数据自身的特点，发现数据中隐藏的结构、规律以及样本之间的关系。

所谓的「无监督」，就是没有外部提供的真实标签来指导模型学习。

### 数据形式

$$
D=\{x_1,x_2,\ldots,x_N\}
$$

其中：

- $x_i$：第 $i$ 个输入样本
- $N$：样本数量

只有输入样本 $x$，没有对应的真实标签 $y$。

### 学习目标

与有监督学习不同，无监督学习的目标不是学习输入与已知标签之间的映射关系，而是学习**数据本身所包含的规律**，例如：

- 数据之间的相似性。
- 数据中隐藏的类别或结构。
- 数据的主要特征。
- 数据的概率分布。

### 学习过程

不同的无监督学习算法具有不同的学习过程，但其共同特点是：根据数据自身构建学习目标，而不是依赖真实标签。

例如，在聚类任务中：

1. 将大量没有标签的样本输入算法。
2. 根据样本的特征计算样本之间的相似程度。
3. 将相似的样本划分到同一个簇中。
4. 根据聚类目标不断优化划分结果。

### 具体例子：猫狗图像聚类

| 输入样本 $x$ |
|---|
| 猫的图片 |
| 狗的图片 |
| 猫的图片 |
| 狗的图片 |

训练时，模型只能看到图片，并不知道哪些图片是猫，哪些图片是狗。

如果使用合适的图像特征和聚类算法，模型可能根据图片之间的相似程度，将图片划分为两个簇：

- 簇 A：大部分是猫的图片。
- 簇 B：大部分是狗的图片。

但是，模型并不知道簇 A 叫作「猫」，簇 B 叫作「狗」。

它只是发现了两组具有不同特征的数据。模型也可能按照颜色、背景等其他特征进行分组，并不一定按照猫狗类别进行划分。

### 常见任务

| 任务 | 学习目标 | 典型算法 |
|---|---|---|
| 聚类 | 将相似的样本划分到同一组 | K-Means、DBSCAN |
| 降维 | 减少数据维度，保留重要信息 | PCA、t-SNE |
| 特征学习 | 学习数据的有效特征表示 | Autoencoder |
| 密度估计 | 学习数据的概率分布 | GMM、KDE |
| 无监督异常检测 | 发现不符合正常数据规律的样本 | Isolation Forest |



# 生成式模型

> [!note]
>
> **基本思想**：通过学习训练数据的概率分布，获得生成与训练数据具有相似分布的新样本的能力。
>
> 生成模型属于无监督学习。

- 设定条件：

  - 假设 **训练数据** 服从 \(p_{\text{data}}(x)\)（\(p_{\text{data}}(x)\)表示真实数据的概率分布）

    - 例如，对于 CIFAR-10 数据集，每张图片的大小为 \(32\times32\times3\)，那么一个样本可以表示为：
      $$
      x= \begin{bmatrix} x_1\\ x_2\\ \vdots\\ x_{3072} \end{bmatrix}
      $$
      因此，\(p_{\text{data}}(x)\) 实际上描述的是这 3072 个像素通道值的联合概率分布。

    - 真实世界中，不同像素组合出现的可能性是不同的。一张具有合理汽车结构的图片，在汽车图像分布下具有较高的可能性，而一张完全随机的噪声图片通常具有极低的可能性。

  - 假设 **产生样本** 服从\[ p_{\text{model}}(x;\theta) \]（\[ p_{\text{model}}(x;\theta) \]表示模型所表示的概率分布）

    其中，由于我们不知道真实数据的概率分布 \(p_{\text{data}}(x)\)，所以希望构建一个具有可学习参数的模型 \[ p_{\text{model}}(x;\theta) \] （其中 \(\theta\) 表示模型中需要学习的参数）

    通过大量训练样本，不断调整模型参数 \(\theta\)，使模型所表示的概率分布逐渐接近真实数据的概率分布。
    \[
    p_{\text{model}}(x;\theta) \approx p_{\text{data}}(x)
    \]

- 生成式模型如何学习数据背后的概率分布？

  上一张图已经介绍了生成式模型的目标：
  \[
  p_{\text{model}}(x)\approx p_{\text{data}}(x)
  \]
  但是，如何得到这个 \(p_{\text{model}}(x)\) 呢？

  主要有两种思路：

  - **显式密度估计（Explicit Density Estimation）**：直接对概率分布进行建模。
  - **隐式密度估计（Implicit Density Estimation）**：不直接对概率密度函数进行建模，而是学习如何生成符合该分布的样本。

  下面我们来讨论 **密度估计**

  1. **什么是密度估计？**

     假设现在有一组身高数据（单位：cm）：
     \[
     D=\{165,172,168,175,180,169,171,173,\ldots\}
     \]
     我们只有有限的样本，却不知道这些样本背后的真实概率分布 \(p_{\text{data}}(x)\)。

     **密度估计（Density Estimation）就是根据已有的样本，估计产生这些样本的概率密度函数。**

     整个过程可以表示为：

     ```
     真实概率分布 p_data(x)（未知）
               │
               │ 采样
               ▼
            训练数据集
               │
               │ 密度估计
               ▼
     估计概率分布 p_model(x)
     ```

     希望最终得到：
     \[
     p_{\text{model}}(x)\approx p_{\text{data}}(x)
     \]
     但是，学习这个分布存在两种不同的思路。

  2. **显式密度估计**

     > **基本思想**：直接定义**概率密度函数的形式**，然后利用训练数据学习其中的**未知参数**。

     例如，假设人的身高服从正态分布：
     \[
     p_{\text{model}}(x;\mu,\sigma) = \frac{1}{\sqrt{2\pi}\sigma} \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)
     \]
     其中：

     - \(x\)：身高。
     - \(\mu\)：均值。
     - \(\sigma\)：标准差。
     - \(p_{\text{model}}(x;\mu,\sigma)\)：模型定义的概率密度函数。

     此时，我们已经明确知道概率密度函数的数学形式，只是不知道参数 \(\mu\) 和 \(\sigma\)。

     假设通过训练数据估计得到：
     \[
     \mu=170,\qquad \sigma=5
     \]
     那么就得到了一个具体的概率密度函数：
     \[
     p_{\text{model}}(x) = \frac{1}{5\sqrt{2\pi}} \exp\left(-\frac{(x-170)^2}{50}\right)
     \]

  3. **隐式密度估计**

     > **基本思想**：不直接定义概率密度函数的具体形式，而是学习一个能够生成符合目标概率分布的样本的函数。

     仍然以身高为例。

     我们不再假设身高服从正态分布，也不直接求解概率密度函数，而是构建一个生成模型：
     \[
     x=G_\theta(z)
     \]
     其中：

     - \(z\)：从某个已知概率分布中采样得到的随机变量。
     - \(G_\theta\)：生成模型，例如一个神经网络。
     - \(\theta\)：生成模型中需要学习的参数。
     - \(x\)：生成的身高数据。

     例如：

     | 随机输入 \(z\) | 生成模型     | 输出 \(x\) |
     | -------------- | ------------ | ---------- |
     | 0.32           | \(G_\theta\) | 168 cm     |
     | -0.56          | \(G_\theta\) | 175 cm     |
     | 1.23           | \(G_\theta\) | 181 cm     |
     | -0.21          | \(G_\theta\) | 171 cm     |
     | 0.85           | \(G_\theta\) | 173 cm     |

     通过不断训练生成模型，使其生成的大量身高数据，在统计分布上尽可能接近真实身高数据。

     虽然我们没有直接定义 \(p_{\text{model}}(x)\) 的概率密度函数，但是生成模型产生的样本仍然服从某个概率分布。

     这个概率分布是由随机变量 \(z\) 和生成函数 \(G_\theta\) 共同决定的。

     这里所谓的**隐式**，就是概率分布没有直接通过概率密度函数来表示，而是隐含在模型的生成过程中。

     GAN（生成对抗网络）就是典型的隐式生成模型。

- 生成式模型如何生成新的样本？

  - 当模型学习到与真实数据相近的概率分布之后，就可以从模型的概率分布中进行采样：
    $$
    x_{\text{new}}\sim p_{\text{model}}(x;\theta)
    $$
    从而获得一个新的样本 \(x_{\text{new}}\)。

  - **例如**：我们提供大量真实的汽车图片用于训练。

    模型通过训练学习到汽车的形状、颜色、车轮、车窗以及这些特征之间的关系。训练完成后，模型就有可能生成一辆训练集中不存在的汽车图片，同时这张图片仍然符合真实汽车图片的统计规律。

---

生成式模型主要有：

![生成式模型.drawio](./assets/生成式模型.drawio.svg)



## PixelRNN 与 PixelCNN

> [!NOTE]
>
> - **似然**：在已经观测到数据的情况下，衡量不同模型参数产生这些数据的可能性大小。
>
> - **似然函数**：以模型参数 \(\theta\) 为自变量、以已观测数据 \(X\) 为固定量的函数，用于衡量不同模型参数对已观测数据的解释程度。
>
>   假设概率模型为 \(P(X\mid\theta)\)，则似然函数定义为：
>   \[
>   \boxed{L(\theta\mid X)=P(X\mid\theta)}
>   \]
>   其中：
>
>   - \(X\)：已经观测到的数据，是固定量。
>   - \(\theta\)：模型的未知参数，是自变量。
>   - \(L(\theta\mid X)\)：参数 \(\theta\) 对已观测数据 \(X\) 的似然值。
>
> - **最大似然估计**：寻找一组参数，使得似然函数取得最大值。
>   \[
>   \hat{\theta}_{\mathrm{MLE}} =\underset{\theta}{\arg\max}\ L(\theta\mid X) =\underset{\theta}{\arg\max}\ \prod_{i=1}^{n}p(x_i\mid\theta)
>   \]
>
> ---
>
> **最简单的例子**
>
> 假设有一枚硬币，设它出现正面的概率为 \(\theta\)，反面的概率为 \(1-\theta\)。
>
> 现在连续抛掷三次硬币，得到以下结果：
> \[
> X=(正面,正面,反面)
> \]
> 假设每次抛掷相互独立，那么：
> \[
>  P(X\mid\theta)=\theta^2(1-\theta)
> \]
>
> - **求概率**
>
>   假设我们已经知道硬币出现正面的概率为：
>   \[
>    \theta=0.5
>   \]
>   那么出现上述结果的概率为：
>   \[
>   P(X\mid\theta=0.5) =0.5^2\times0.5=0.125
>   \]
>   也就是说，**已知参数，推测数据出现的可能性。**
>
> - **求似然**
>
>   - 现在反过来，我们不知道硬币出现正面的概率，但是已经观察到了数据：
>     \[
>     X=(正面,正面,反面)
>     \]
>     我们希望通过已经观察到的数据，判断哪个参数 \(\theta\) 更合理。
>
>   - 定义似然函数：
>     \[
>     L(\theta\mid X)=P(X\mid\theta)=\theta^2(1-\theta)
>     \]
>     尝试代入不同的参数：
>
>     | 参数 \(\theta\) | 似然值 \(L(\theta\mid X)\) |
>     | --------------- | -------------------------- |
>     | 0.1             | 0.009                      |
>     | 0.3             | 0.063                      |
>     | 0.5             | 0.125                      |
>     | 0.6             | 0.144                      |
>     | **0.667（约）** | **0.1481**                 |
>     | 0.8             | 0.128                      |
>     | 0.9             | 0.081                      |
>     | 1.0             | 0                          |
>
>     可以发现，当 \(\theta=\frac{2}{3}\) 时，似然值最大。
>
>     这说明在上述模型下，参数 \(\theta=\frac{2}{3}\) 最能解释我们已经观察到的数据。
>
>     也就是说，**已知数据，衡量不同参数对数据的解释能力。**

> **核心思想**：将图像中的像素按照一定顺序排列，每次根据已经生成的像素，预测下一个像素的条件概率分布，并从该概率分布中采样，得到下一个像素的值。

- PixelRNN 与 PixelCNN 都是指定了一个密度模型（也就是显式概率密度建模）：

  利用链式准则将图像 x 的生成概率转变为每个像素生成概率的乘积：
  $$
  \begin{aligned}
  p(x)&=\prod_{i=1}^{n}p(x_i\mid x_1,\ldots,x_{i-1})\\
  &=p(x_1)p(x_2\mid x_1)p(x_3\mid x_1,x_2)\cdots p(x_n\mid x_1,\ldots,x_{n-1})
  \end{aligned}
  $$
  其中：

  - \(x\)：一张完整的图像。
  - \(x_i\)：图像中的第 \(i\) 个像素。

  - $p(x)$：图像$x$的似然（在给定生成式模型的情况下，该模型生成某一张指定图像的可能性有多大）

- 那么我们已经有了密度模型，接下来PixelRNN 与 PixelCNN的任务就是学习这个模型。

  学习的过程 也就是 最大化训练数据的似然。



### PixelRNN

> [!note]
>
> - **CNN（卷积神经网络）：** 主要用于提取数据的局部特征和空间结构关系。
>
> - **RNN（循环神经网络）：** 主要用于对序列数据进行建模，捕获序列数据中不同时间步之间的依赖关系。

- 总体流程：从图像左上角开始产生像素。将像素生成看成一个序列生成的问题，利用**RNN（LSTM）的序列描述能力**来生成新的像素。

  <img src="./assets/Code_Generated_Image-1796868861841-2.gif" alt="Code_Generated_Image" style="zoom: 50%;" />

- 缺陷: 序列生成整张图片太慢了！

  因为PixelRNN的缺陷太明显了，所以后面被改进为PixelCNN



### PixelCNN

- **核心思想**：基于**已生成的像素**，利用CNN来生成新的像素

#### PixelCNN 的训练过程

![PixelCNN_训练过程_LaTeX.drawio](./assets/PixelCNN_训练过程_LaTeX.drawio.svg)

PixelCNN 的训练目标是：**通过不断调整卷积神经网络的参数 \(\theta\)，最大化真实训练图像的似然，使网络学习到图像中像素之间的条件概率关系。**

下面以一张 \(2\times2\) 的8位灰度图像为例，完整说明 PixelCNN 的训练过程。

1. 训练目标

   假设一张图片共有 \(n\) 个像素，按照从左到右、从上到下的顺序排列：

   $$
   x=(x_1,x_2,\ldots,x_n)
   $$

   根据概率的链式法则：

   $$
   \begin{aligned}
   p_\theta(x)&=p_\theta(x_1,x_2,\ldots,x_n)\\
   &=p_\theta(x_1)
   p_\theta(x_2\mid x_1)
   p_\theta(x_3\mid x_1,x_2)
   \cdots
   p_\theta(x_n\mid x_1,\ldots,x_{n-1})\\
   &=\prod_{i=1}^{n}p_\theta(x_i\mid x_1,\ldots,x_{i-1})
   \end{aligned}
   $$

   其中：

   - \(x_i\)：第 \(i\) 个像素的真实像素值。
   - \(\theta\)：PixelCNN 中所有可训练的网络参数。
   - \(p_\theta(x_i\mid x_1,\ldots,x_{i-1})\)：根据前面的像素，预测出当前像素取真实值的概率。
   - \(p_\theta(x)\)：当前网络参数下，整张图片出现的概率。

   **每一个条件概率分布，都是通过前面所说的掩码卷积神经网络和 Softmax 函数得到的。**

2. 举一个最简单的例子

   - 假设训练数据是一张 \(2\times2\) 的灰度图片：

     $$
     x=
     \begin{bmatrix}
     100&120\\
     130&150
     \end{bmatrix}
     $$

     按照像素生成顺序：

     $$
     x_1=100,\quad x_2=120,\quad x_3=130,\quad x_4=150
     $$

   - 将这张真实图片输入 PixelCNN，经过掩码卷积和 Softmax，每个像素位置都会输出一个包含256种像素取值的概率分布。

     假设从这些概率分布中，取出真实像素值对应的概率：

     | 像素    | 真实像素值 | 对应的条件概率                                    | 假设预测概率 |
     | ------- | ---------: | ------------------------------------------------- | -----------: |
     | \(x_1\) |        100 | \(p_\theta(x_1=100)\)                             |          0.2 |
     | \(x_2\) |        120 | \(p_\theta(x_2=120\mid x_1=100)\)                 |          0.6 |
     | \(x_3\) |        130 | \(p_\theta(x_3=130\mid x_1=100,x_2=120)\)         |          0.4 |
     | \(x_4\) |        150 | \(p_\theta(x_4=150\mid x_1=100,x_2=120,x_3=130)\) |          0.5 |

     那么整张图片出现的概率为：

     $$
     \begin{aligned}
     p_\theta(x)&=\prod_{i=1}^{4}p_\theta(x_i\mid x_1,\ldots,x_{i-1})\\
     &=0.2\times0.6\times0.4\times0.5\\
     &=0.024
     \end{aligned}
     $$

     由于训练图片 \(x\) 是固定的，网络参数 \(\theta\) 是可变的，因此这个表达式就可以作为关于 \(\theta\) 的**似然函数**：

     $$
     L(\theta\mid x)=p_\theta(x)=0.024
     $$


   - 我们希望通过不断调整 PixelCNN 的网络参数 \(\theta\)，使真实训练图片出现的概率尽可能大。

     假设经过多次训练，模型输出的概率发生了变化：

     | 像素    | 真实像素值 | 训练前的概率 | 训练后的概率 |
     | ------- | ---------: | -----------: | -----------: |
     | \(x_1\) |        100 |          0.2 |          0.4 |
     | \(x_2\) |        120 |          0.6 |          0.7 |
     | \(x_3\) |        130 |          0.4 |          0.6 |
     | \(x_4\) |        150 |          0.5 |          0.8 |

     训练前的似然值：

     $$
     L(\theta_{\text{old}}\mid x)=0.2\times0.6\times0.4\times0.5=0.024
     $$

     训练后的似然值：

     $$
     L(\theta_{\text{new}}\mid x)=0.4\times0.7\times0.6\times0.8=0.1344
     $$

     可以发现：

     $$
     L(\theta_{\text{new}}\mid x)>L(\theta_{\text{old}}\mid x)
     $$

     这说明训练后的网络参数能够更好地解释这张训练图片。

     **这就是最大化训练数据的似然。**

#### PixelCNN 训练完成之后的图像生成过程

![PixelCNN_图像生成过程_LaTeX.drawio](./assets/PixelCNN_图像生成过程_LaTeX.drawio.svg)

- 假设我需要生成某个图像中的某个中间像素（图中的黑色部分）。

- 设置一个卷积核 \(W\)（比如说 \(5\times5\)）。

- 为了防止卷积过程中获取当前需要预测的像素点及其后面像素点的信息，PixelCNN 引入了**掩码卷积（Masked Convolution）**，使卷积核只能获取当前像素点前面的像素信息。

  例如，一个 \(5\times5\) 的掩码：

  $$
  \begin{gathered}
  M=
  \begin{bmatrix}
  1&1&1&1&1\\
  1&1&1&1&1\\
  1&1&\color{red}{0}&0&0\\
  0&0&0&0&0\\
  0&0&0&0&0
  \end{bmatrix}\\[10pt]
  \begin{array}{l}
  1：\text{允许使用该位置的像素信息。}\\
  0：\text{禁止使用该位置的像素信息。}\\
  \color{red}{0}：\text{当前需要预测的像素位置。}
  \end{array}
  \end{gathered}
  $$

  假设原始卷积核为 \(W\)，则掩码后的卷积核为：

  $$
  W'=W\odot M
  $$

  其中 \(\odot\) 表示逐元素相乘。

- 然后通过多层掩码卷积神经网络，对该**像素点前面的像素**进行特征提取，得到当前像素点对应的256个分数（Logits，以8位灰度图像为例）。

- 通过 **Softmax 函数**，将这256个分数转换为当前像素点的像素值的条件概率分布（像素值为 \(0\sim255\) 的概率分布）：

  $$
  P_\theta(x_i=k\mid x_1,x_2,\ldots,x_{i-1})
  =\frac{e^{z_k}}{\displaystyle\sum_{j=0}^{255}e^{z_j}},
  \quad k\in\{0,1,\ldots,255\}
  $$

- 随后从该概率分布中进行随机采样，得到当前像素的实际取值：

  $$
  x_i\sim P_\theta(x_i\mid x_1,x_2,\ldots,x_{i-1})
  $$

- 将当前生成的像素作为已知像素，按照从左到右、从上到下的顺序继续生成下一个像素，重复上述过程，直到生成完整的图像。



### 优缺点

优点:
- 似然函数可以精确计算
- 利用似然函数的值可以有效地评估模型性能

缺点:

- 序列产生 => 慢



## 变分自编码器（VAE）

### 自编码器

#### 自编码器的组成

> 自编码器由两个部分组成：
>
> - **编码器（Encoder）：** 将输入数据映射为潜在特征表示，通常用于降维、压缩和特征提取。
> - **解码器（Decoder）：** 根据潜在特征表示，尽可能重建原始输入数据。

![encoder_diagram.drawio](./assets/encoder_diagram.drawio.svg)

- **编码器**

  - 我们希望 输入数据 经过编码器编码 后，**得到的数据$z$的维度比原始数据$x$小**

  - Q: 那么，特征降维有什么作用?

    A: 希望降维后的特征仅保留数据中有意义的信息

- **解码器**
  
  - 我们希望 输入编码数据$z$ 进入解码器后，**得到的数据$\hat{x}$能尽量与原始数据$x$相似**
  
    举个例子：

\[
\underbrace{x}_{\text{原始图像}} \xrightarrow{\text{4层卷积}} \underbrace{z}_{\text{潜在特征}} \xrightarrow{\text{4层上采样卷积}} \underbrace{\hat{x}}_{\text{重构图像}}
\]

- **编码器**（由4层卷积构成）

  编码器通过4层卷积网络，逐步提取原始图像中的特征，通常同时压缩图像的空间维度。
  \[
  \underbrace{32\times32\times3}_{\text{原始图像}} \xrightarrow{\text{Conv}_1} 16\times16\times32 \xrightarrow{\text{Conv}_2} 8\times8\times64 \xrightarrow{\text{Conv}_3} 4\times4\times128 \xrightarrow{\text{Conv}_4} \underbrace{2\times2\times256}_{\text{潜在特征}}
  \]

- **解码器**（由4层上采样卷积构成）

  解码器通过4层上采样卷积，逐步恢复图像的空间维度。
  \[
  \underbrace{2\times2\times256}_{\text{潜在特征}} \xrightarrow{\text{UpConv}_1} 4\times4\times128 \xrightarrow{\text{UpConv}_2} 8\times8\times64 \xrightarrow{\text{UpConv}_3} 16\times16\times32 \xrightarrow{\text{UpConv}_4} \underbrace{32\times32\times3}_{\text{重构图像}}
  \]



#### 自编码器如何训练？

1. **输入原始数据**

   假设输入数据为 $x= \begin{bmatrix} x_1\\ x_2\\ \vdots\\ x_d \end{bmatrix} \in\mathbb{R}^{d}$ 

   例如，一张 \(32\times32\) 的 RGB 图像 $x\in\mathbb{R}^{3072}$

   自编码器将原始输入数据同时作为网络的输入和重构目标。

2. **编码器（Encoder）**

   - 通过编码器对原始数据 \(x\) 进行特征提取，得到潜在特征 \(z\)。
     $$
     \boxed{z=f_\theta(x)}
     $$
     其中：

     - \(f_\theta\)：编码器网络。
     - \(\theta\)：编码器的所有可训练参数。
     - \(x\)：原始输入数据。
     - \(z\)：编码后的潜在特征。

   - 假设编码器采用前面提到的4层卷积网络：
     $$
     \underbrace{32\times32\times3}_{x} \xrightarrow{\text{Conv}_1} 16\times16\times32 \xrightarrow{\text{Conv}_2} 8\times8\times64 \xrightarrow{\text{Conv}_3} 4\times4\times128 \xrightarrow{\text{Conv}_4} \underbrace{2\times2\times256}_{z}
     $$
     将原始图像压缩为低维潜在特征。

3. **解码器（Decoder）**

   - 通过解码器对潜在特征 \(z\) 进行解码，得到重构数据 \(\hat{x}\)。
     \[
     \boxed{\hat{x}=g_\phi(z)}
     \]
     其中：

     - \(g_\phi\)：解码器网络。
     - \(\phi\)：解码器的所有可训练参数。
     - \(z\)：编码后的潜在特征。
     - \(\hat{x}\)：重构后的数据。

   - 假设解码器采用4层上采样卷积网络：
     
     
     $$
     \underbrace{2\times2\times256}_{z} \xrightarrow{\text{UpConv}_1} 4\times4\times128 \xrightarrow{\text{UpConv}_2} 8\times8\times64 \xrightarrow{\text{UpConv}_3} 16\times16\times32 \xrightarrow{\text{UpConv}_4} \underbrace{32\times32\times3}_{\hat{x}}
     $$
   
   > 因此，完整的前向传播过程可以表示为：
   > $$
   > \underbrace{x}_{\text{原始数据}} \xrightarrow{f_\theta} \underbrace{z}_{\text{潜在特征}} \xrightarrow{g_\phi} \underbrace{\hat{x}}_{\text{重构数据}}
   > $$
   > 即：
   > $$
   > \boxed{\hat{x}=g_\phi(f_\theta(x))}
   > $$
   
4. **计算损失函数（Loss Function）**

   - 图中使用的是 **L2 重构损失（平方 L2 范数）**，用于衡量原始数据 \(x\) 与重构数据 \(\hat{x}\) 之间的差异。
     \[
     \begin{aligned} \mathcal{L}(\theta,\phi) &=\|x-\hat{x}\|_2^2\\ &=\sum_{i=1}^{d}(x_i-\hat{x}_i)^2\\ &=\|x-g_\phi(f_\theta(x))\|_2^2 \end{aligned}
     \]
     其中 \(d\) 为原始输入数据的维度。

   - **举一个简单的例子**

     假设原始输入数据为：
     $$
     x= \begin{bmatrix} 1\\2\\3\\4 \end{bmatrix}
     $$
     经过编码器得到一个低维特征：
     $$
     z= \begin{bmatrix} 0.8\\1.5 \end{bmatrix}
     $$
     经过解码器得到重构数据：
     \[
     \hat{x}= \begin{bmatrix} 0.8\\2.2\\2.5\\3.8 \end{bmatrix}
     \]
     那么 L2 重构损失为：
     $$
     \begin{aligned}
     \mathcal{L} &=\|x-\hat{x}\|_2^2\\ &=(1-0.8)^2+(2-2.2)^2+(3-2.5)^2+(4-3.8)^2\\ &=0.04+0.04+0.25+0.04\\ &=0.37 
     \end{aligned}
     $$
     损失越小，说明重构数据越接近原始输入数据。

     如果在平方 L2 损失的基础上除以数据维度 \(d\)，则得到均方误差（MSE）：
     \[
     \mathcal{L}_{\mathrm{MSE}}=\frac{1}{d}\|x-\hat{x}\|_2^2
     \]

5. **反向传播（Backward Propagation）**

   ![自编码器计算图.drawio](./assets/自编码器计算图.drawio-1796884831213-10.svg)

   由于损失函数同时取决于 **编码器参数 \(\theta\)** 和 **解码器参数 \(\phi\)**：
   \[
   \mathcal{L}(\theta,\phi)=\|x-g_\phi(f_\theta(x))\|_2^2
   \]
   因此，需要分别计算损失函数对两部分网络参数的梯度。

   - **解码器的参数梯度：**
     \[
     \frac{\partial\mathcal{L}}{\partial\phi}
     =
     \underbrace{\frac{\partial\mathcal{L}}{\partial\hat{x}}}_{\text{损失函数}}
     \underbrace{\frac{\partial\hat{x}}{\partial\phi}}_{\text{解码器}}
     \]

   - **编码器的参数梯度：**
     \[
     \frac{\partial\mathcal{L}}{\partial\theta}
     =
     \underbrace{\frac{\partial\mathcal{L}}{\partial\hat{x}}}_{\text{损失函数}}
     \underbrace{\frac{\partial\hat{x}}{\partial z}}_{\text{解码器}}
     \underbrace{\frac{\partial z}{\partial\theta}}_{\text{编码器}}
     \]

   这里使用链式法则，梯度从损失函数经过解码器，再传播到编码器。



#### 预训练编码器的微调

> **已训练完毕的编码器** 可以作为 **有监督学习** 的 **初始特征提取模型**。

> [!note]
>
> 在实际应用中，人们发现，虽然自编码器能够通过无监督学习提取输入数据的特征，但在图像分类等下游任务中，其提取的特征往往不如通过有监督学习训练的 VGG 网络所提取的特征具有判别能力。
>
> 这是因为无监督学习中的自编码器主要以数据重构为优化目标，关注如何保留原始数据中的信息；而有监督学习则利用真实标签提供监督信号，引导网络提取与目标任务相关的判别性特征。
>
> 因此，无监督学习与有监督学习在优化目标、学习机制以及所提取的特征表示等方面仍然存在明显差异。

<img src="./assets/supervised_finetuning_diagram.drawio.svg" alt="supervised_finetuning_diagram.drawio"  />

![Encoder_微调_反向传播计算图-01 编码器微调｜完整计算图.drawio](./assets/Encoder_微调_反向传播计算图-01 编码器微调｜完整计算图.drawio.svg)

1. **无监督预训练（Pre-training）**

   （这就是上面所说的自编码器训练过程）

   - **前向传播**：使用大量**无标签数据**训练自编码器：
     \[
     \underbrace{x}_{\text{输入数据}} \xrightarrow{f_\theta} \underbrace{z}_{\text{潜在特征}} \xrightarrow{g_\phi} \underbrace{\hat{x}}_{\text{重构数据}}
     \]

   - **反向传播**：通过计算重构损失：
     $$
     \mathcal{L}_{\mathrm{rec}}(\theta,\phi)=\|x-g_\phi(f_\theta(x))\|_2^2
     $$
     反向传播，不断更新 **编码器参数 \(\theta\)**  和 **解码器参数 \(\phi\)**

   - 训练完成后，编码器已经具备一定的特征提取能力，例如提取图像中的颜色、纹理、边缘和形状等信息。

     那么在之前我们学习的**图像分类任务**中，实际上需要一个好的特征提取器，而刚好**编码器（Encoder）**可以充当特征提取器的角色。

     那么我们思考一下，能否将已经训练好的**编码器** 作为 图像分类网络中的特征提取网络，替代原本负责特征提取的**卷积神经网络（CNN）**，然后将提取出的特征输入到**分类器（例如全连接神经网络）**中，完成图像分类任务呢？答案是可以的。

     那么，我们可以利用少量有标签的数据，将分类器的预测结果与真实标签进行比较，计算分类损失（例如交叉熵损失），再通过反向传播，同时调整分类器和编码器的网络参数，使编码器提取的特征更加适合当前的分类任务。

     这个过程就称为**编码器微调（Encoder Fine-tuning）**。

2. **编码器微调（Fine-tuning）**

   虽然经过预训练的编码器已经具备一定的特征提取能力，但是提取的特征不一定适合具体的分类任务。

   - **前向传播**：

     因此，移除解码器，在编码器后面添加分类器，利用少量有标签数据进行有监督学习。
     $$
     \underbrace{x}_{\text{输入数据}} \xrightarrow{\text{预训练编码器}} \underbrace{z}_{\text{潜在特征}} \xrightarrow{\text{分类器}} \underbrace{\hat{y}}_{\text{预测概率}}
     $$

   - **反向传播**：

     通过计算分类损失：
     $$
     \mathcal{L}_{\mathrm{cls}}=-\sum_{k=1}^{c}y_k\log\hat{y}_k
     $$
     反向传播，同时更新分类器和编码器的参数，使编码器提取的特征更加适合当前分类任务。



#### 利用解码器生成新的图像

前面学习自编码器时，我们主要关注如何通过重构任务学习特征 \(z\)

那么，**如果不输入原始图像，而是直接给解码器输入一个潜在特征 \(z\)，会生成什么样的图像？**

##### 基础概念

> **潜在特征（Latent Feature）：** 某一个输入数据经过编码器得到的特征向量。
>
> **潜在空间（Latent Space）：** 潜在特征向量所处的整个空间。

- **潜在空间**是如何产生的？

  假设有一个自编码器，将 \(28\times28\) 的手写数字图像编码为二维特征：
  \[
  \underbrace{x\in\mathbb{R}^{784}}_{\text{原始图像}} \xrightarrow{\text{Encoder}} \underbrace{z\in\mathbb{R}^{2}}_{\text{潜在特征}} \xrightarrow{\text{Decoder}} \underbrace{\hat{x}\in\mathbb{R}^{784}}_{\text{重构图像}}
  \]

  - 其中，编码器输出的<font color="red">潜在特征</font>为：
    $$
    z=f_\theta(x)= \begin{bmatrix} z_1\\ z_2 \end{bmatrix}
    $$

  - 由于 \(z\) 是一个二维向量，因此可以将其表示为二维坐标系中的一个点。这个二维坐标系就是<font color="red">潜在空间</font>：
    $$
    \underbrace{\mathcal{Z}}_{\text{潜在特征空间}}
    =
    \underbrace{\mathbb{R}^2}_{\text{二维实数空间}}
    $$

- 举一个简单的例子

  假设将不同的手写数字图像输入已经训练好的编码器，得到以下潜在特征（假设数据）：

  | 输入图像  | 编码后的潜在特征 |
  | --------- | ---------------- |
  | 手写数字0 | \((-1.5,0)\)     |
  | 手写数字1 | \((1.5,0)\)      |
  | 手写数字3 | \((0,1.5)\)      |
  | 手写数字7 | \((0.5,-0.5)\)   |
  | 手写数字9 | \((0,-1.5)\)     |

  整个坐标空间就是**潜在空间**，而其中的每一个点就是一个潜在特征向量。



##### 举个例子

- 我们知道，解码器就是将特征还原成一个图片（生图），比如说：
  $$
  \underbrace{z}_{\text{潜在特征}}
  \xrightarrow{\text{Decoder}}
  \underbrace{\hat{x}}_{\text{生成图像}}
  $$
  <img src="./assets/image-20261210164426250.png" alt="image-20261210164426250" style="zoom:33%;" />

- 因为我们举的例子中的特征是二维的，所以可以将其表示为二维空间中的一个坐标点。
  $$
  \underbrace{
  z=\begin{bmatrix}z_1\\z_2\end{bmatrix}
  }_{\text{潜在特征}}
  \in
  \underbrace{\mathcal{Z}}_{\text{潜在空间}}
  =
  \underbrace{\mathbb{R}^2}_{\text{二维实数空间}}
  $$
  ![latent_space_2d_diagram.drawio](./assets/latent_space_2d_diagram.drawio-1796902282347-2.svg)

  其中：

  - **潜在特征（Latent Feature）：** 二维空间中的一个特征向量，也就是一个坐标点。
  - **潜在空间（Latent Space）：** 潜在特征向量所处的整个二维空间。编码图像

- 当我们把 **潜在特征** 都映射到 **潜在空间**，就可以得到：

  ![image-20261210191902629](./assets/image-20261210191902629.png)



### 变分自编码器

#### 为什么需要变分自编码器？

既然我们已经有<font color="red">自编码器</font>了，那为什么还需要<font color="red">变分自编码器</font>呢？

我们来看这样一个问题：**自编码器**能够使用编码器**编码图像**为**潜在特征**，然后使用解码器将**潜在特征**解码为**生成图像**。但是，当我们希望将自编码器作为一个生成模型时，我们希望能够直接从潜在空间（码空间）中随机采样一个潜在特征，并将其输入解码器，用于生成新的图像。但是神经网络可能没有学习过这个随机采样的值，我们能指望神经网络能够输出一个正确的**生成图像**吗？很显然是不可行的。

这是因为**普通自编码器**的训练目标仅仅是最小化原始图像与重构图像之间的误差，并没有**对潜在特征在潜在空间中的分布进行显式约束**。因此，编码器提取出的潜在特征可能分布不均匀，潜在空间中可能存在大量未被训练样本覆盖的区域。当我们从这些区域中随机采样一个潜在特征时，解码器可能无法生成合理的图像。所以我们需要 **变分自编码器**

<img src="./assets/image-20261211092733637.png" alt="image-20261211092733637" style="zoom: 33%;" />



#### 什么是变分自编码器？

> VAE 不再将一张图片直接编码为一个确定的潜在特征$z$，而是将其编码为一个**概率分布**，再从该概率分布中随机采样潜在特征。

![vae_reparameterization.drawio](./assets/vae_reparameterization.drawio.svg)

- **编码器的输出**

  假设我们希望将输入图像编码为一个三维潜在特征。

  > - **普通自编码器（AE）：** 编码器只需要输出一个三维向量，用于表示一个确定的潜在特征。
  >   \[
  >   x\xrightarrow{\text{Encoder}} \underbrace{ \boldsymbol{z}= \begin{bmatrix} z_1\\z_2\\z_3 \end{bmatrix} }_{\text{一个三维向量}}
  >   \]
  >   <img src="./assets/下载.svg" alt="下载" style="zoom: 25%;" />
  >
  > - **变分自编码器（VAE）：** 假设潜在特征服从三维正态分布（各维度条件独立），因此编码器需要输出两个三维向量，分别用于表示该正态分布的均值和标准差。
  >   \[
  >   x\xrightarrow{\text{Encoder}} \underbrace{ \boldsymbol{m}= \begin{bmatrix} m_1\\m_2\\m_3 \end{bmatrix} }_{\text{均值向量}} \quad \underbrace{ \boldsymbol{\sigma}= \begin{bmatrix} \sigma_1\\\sigma_2\\\sigma_3 \end{bmatrix} }_{\text{标准差向量}}
  >   \]
  >   <img src="./assets/下载 (1).svg" alt="下载 (1)" style="zoom:25%;" />

  - **均值向量**
    \[
    \underbrace{
    \boldsymbol{m}=
    \begin{bmatrix}
    m_1\\m_2\\m_3
    \end{bmatrix}
    }_{\text{均值向量}}
    \]
    其中，\(m_1、m_2、m_3\) 分别表示三个潜在特征分量对应的概率分布的均值。

    - 例如，输入一张手写数字0的图片，编码器输出：
      $$
      \boldsymbol{m}= \begin{bmatrix} 1\\2\\3 \end{bmatrix}
      $$
      这就表示该图片对应的潜在特征概率分布，以三维空间中的 \((1,2,3)\) 为中心。

  - **标准差向量**
    \[
    \underbrace{
    \boldsymbol{\sigma}=
    \begin{bmatrix}
    \sigma_1\\\sigma_2\\\sigma_3
    \end{bmatrix}
    }_{\text{标准差向量}}
    \]
    其中，\(\sigma_1、\sigma_2、\sigma_3\) 分别控制三个潜在特征分量在各自均值附近的分散程度。

- **随机噪声**

  - **什么是随机噪声？**
    $$
    \underbrace{
    \boldsymbol{e}=
    \begin{bmatrix}
    e_1\\e_2\\e_3
    \end{bmatrix}
    }_{\text{随机噪声向量}}
    \sim\mathcal{N}(\boldsymbol{0},I)
    $$
    它表示从标准正态分布中随机采样得到的噪声：\[ \boldsymbol{e}\sim\mathcal{N}(\boldsymbol{0},I) \]，也就是 \[ e_i\sim\mathcal{N}(0,1),\qquad i=1,2,3 \]

  - **为什么还需要随机噪声？**

    现在我们已经通过**编码器**得到了 `均值` 和 `标准差`，也就确定了`概率分布`。

    但是**解码器**需要输入的是一个**具体的三维潜在特征**，而不是**两个描述概率分布的向量。**

    因此，我们需要从这个概率分布中随机采样一个潜在特征。

    首先，从标准正态分布中独立采样三个随机数：
    $$
    \underbrace{
    \boldsymbol{e}=
    \begin{bmatrix}
    e_1\\e_2\\e_3
    \end{bmatrix}
    }_{\text{随机噪声向量}}
    \sim\mathcal{N}(\boldsymbol{0},I)
    $$

    例如，某一次随机采样得到：
    $$
    \boldsymbol{e}=
    \begin{bmatrix}
    0.5\\-1\\0.8
    \end{bmatrix}
    $$

    然后通过标准差控制噪声的大小：
    $$
    \underbrace{
    \boldsymbol{\sigma}\odot\boldsymbol{e}
    }_{\text{实际添加的噪声}}
    =
    \begin{bmatrix}
    0.1\\0.5\\1
    \end{bmatrix}
    \odot
    \begin{bmatrix}
    0.5\\-1\\0.8
    \end{bmatrix}
    =
    \begin{bmatrix}
    0.05\\-0.5\\0.8
    \end{bmatrix}
    $$

    最后，将噪声添加到均值向量上：
    $$
    \begin{aligned}
    \boldsymbol{z}&=\boldsymbol{m}+\boldsymbol{\sigma}\odot\boldsymbol{e}\\[8pt]
    &=\begin{bmatrix}1\\2\\3\end{bmatrix}+
    \begin{bmatrix}0.05\\-0.5\\0.8\end{bmatrix}\\[8pt]
    &=\begin{bmatrix}1.05\\1.5\\3.8\end{bmatrix}
    \end{aligned}
    $$

    这个 \(\boldsymbol{z}\) 才是最终输入解码器的潜在特征。
    $$
    \underbrace{\boldsymbol{z}}_{\text{采样得到的潜在特征}}
    \xrightarrow{\text{Decoder}}
    \underbrace{\hat{x}}_{\text{重构图像}}
    $$

- **潜在特征**
  $$
  \underbrace{\boldsymbol{z}}_{\text{潜在特征}}
  =
  \underbrace{\boldsymbol{m}}_{\text{原始编码}}
  +
  \underbrace{
  \underbrace{\boldsymbol{\sigma}}_{\text{编码器学习得到}}
  \odot
  \underbrace{\boldsymbol{e}}_{\text{随机采样得到}}
  }_{\text{实际添加的噪声}}
  $$



#### 变分自编码器的效果

1.  **变分自编码器是如何学习的？**

   VAE 不再将一张图片编码为一个确定的潜在特征，而是将其编码为一个**潜在特征的概率分布**。

   - 假设编码器输出以下参数（示例数据）：

     **满月**对应的潜在特征分布：
     $$
     \begin{gathered}
     m^{(1)}=-1,\qquad \sigma^{(1)}=0.5\\[6pt]
     q_\theta(z\mid x^{(1)})=\mathcal{N}(-1,0.25)
     \end{gathered}
     $$

     **半月**对应的潜在特征分布：
     $$
     \begin{gathered}
     m^{(2)}=1,\qquad \sigma^{(2)}=0.5\\[6pt]
     q_\theta(z\mid x^{(2)})=\mathcal{N}(1,0.25)
     \end{gathered}
     $$

     然后通过重参数化技巧进行随机采样：
     $$
     \underbrace{z}_{\text{潜在特征}}
     =
     \underbrace{m}_{\text{分布中心}}
     +
     \underbrace{\sigma e}_{\text{实际添加的噪声}},
     \qquad e\sim\mathcal{N}(0,1)
     $$
     <img src="./assets/image-20261211112750660.png" alt="image-20261211112750660" style="zoom: 67%;" />

   -  添加噪声后，解码器学习到了什么？

     假设我们反复将满月图片输入 VAE，每次采样不同的随机噪声。

     - 对于**满月**：
       \[
       z^{(1)}=-1+0.5e
       \]

       | 随机噪声 \(e\) | 采样得到的潜在特征 \(z^{(1)}\) | 期望重构结果 |
       | -------------- | ------------------------------ | ------------ |
       | -1.0           | -1.5                           | 满月         |
       | -0.5           | -1.25                          | 满月         |
       | 0              | -1.0                           | 满月         |
       | 0.5            | -0.75                          | 满月         |
       | 1.0            | -0.5                           | 满月         |

     - 对于**半月**：
       $$
       z^{(2)}=1+0.5e
       $$

       | 随机噪声 \(e\) | 采样得到的潜在特征 \(z^{(2)}\) | 期望重构结果 |
       | -------------- | ------------------------------ | ------------ |
       | -1.0           | 0.5                            | 半月         |
       | -0.5           | 0.75                           | 半月         |
       | 0              | 1.0                            | 半月         |
       | 0.5            | 1.25                           | 半月         |
       | 1.0            | 1.5                            | 半月         |

       也就是说：

       - **普通自编码器**只需要学习一个潜在特征点与满月之间的映射关系。
       - **变分自编码器**则通过**反复随机采样**，学习均值附近多个潜在特征点与满月之间的映射关系。

       **从学习一个点，变成了学习一个概率分布所覆盖的区域。**

2. **为什么中间可以生成过渡的月亮图片？**

   当两个概率分布存在一定程度的重叠时，中间区域的潜在特征就有机会在训练过程中被采样到。

   ![下载 (3)](./assets/下载 (3).svg)



## 生成对抗网络（GAN）

- **问题**：希望从真实数据分布中采样生成新的数据，但真实数据分布往往是高维、复杂且未知的，因此难以直接实现采样。

  - **数据分布的维度很高**：例如，希望采样生成一张人脸图像，一张 \(100\times100\) 的灰度图像展开后就是一个 10000 维的向量，而实际使用的图像展开后可能是几十万维甚至上百万维的向量。因此，人脸图像的概率分布是一个**高维联合概率分布**。
  - **数据分布复杂且未知**：人脸图像的各个像素之间存在复杂的相关性和结构关系，其概率分布难以使用常见的简单概率分布准确描述。我们虽然拥有大量来自真实数据分布的训练样本，却不知道真实数据分布的具体数学表达式，因此难以直接从该分布中采样新的数据。

- **解决方案**：

  - **采样**：既然我们无法直接从复杂的分布中采样，那么就先从一个容易采样的简单分布中获取数据
  - **映射**：然后，学习一种映射将 这个简单的分布 变换到 训练样本分布（复杂的分布）

  Q：问题来了，用什么方法能够实现这个**复杂的映射**呢？

  A：使用神经网络



### 训练GAN: 两个玩家的游戏

![image-20261211134152878](./assets/image-20261211134152878.png)

- **GAN的核心思想**：
  - **生成网络**: 期望能够产生尽量真实的图片，进而骗过判别器
  - **判别网络**: 期望能够准确的区分真假图片



#### 训练方式

> [!note]
>
> **Minimax**
>
> - 概念：
>
>   **Minimax（极小极大）训练方式**是一种`对抗式优化方法`，其中两个参与者具有相互对立的优化目标：一个希望目标函数尽可能大，另一个希望目标函数尽可能小。
>
> - 数学表达式：
>   \[
>   \min_x\max_y V(x,y)
>   \]
>   其中：
>
>   - \(V(x,y)\)：双方共同的目标函数。
>   - \(x\)：最小化方所控制的参数，希望 \(V(x,y)\) 尽可能小。
>   - \(y\)：最大化方所控制的参数，希望 \(V(x,y)\) 尽可能大。
>
>   双方具有相互对立的优化目标。
>
> - 一个简单的例子：
>
>   - 假设有两个参与者 A 和 B，共同的目标函数为：
>     $$
>     V(x,y)=x^2-y^2
>     $$
>     假设 \(x,y\in[0,10]\)。
>
>     - A 控制 \(x\)，希望 \(x\) 和 \(y\) 的距离尽可能小（使$V$尽可能小）。
>     - B 控制 \(y\)，希望 \(x\) 和 \(y\) 的距离尽可能大（使$V$尽可能大）。
>
>   - 那么优化目标就是：
>     $$
>     \min_{x\in[0,10]}\max_{y\in[0,10]}(x^2-y^2)
>     $$
>
>   - 因为A的目标是控制$x$，所以对$x$求偏导：\[ \frac{\partial V}{\partial x}=2x \]
>
>     设置A的学习率为$\alpha$
>
>     A希望$V$尽可能小，所以进行**梯度下降**，所以**梯度更新函数**为：$x_{t+1}=x_t-\alpha\cdot2x_t$
>
>     因为B的目标是控制$y$，所以对$y$求偏导：\[ \frac{\partial V}{\partial y}=-2y \]
>
>     设置B的学习率为$\beta$
>
>     A希望$V$尽可能大，所以进行**梯度上升**，所以**梯度更新函数**为：$x_{t+1}=x_t+\alpha\cdot(-2y_t)$
>
>     假设初始参数与学习率为：\[ \begin{aligned} x_0&=2\\ y_0&=8\\ \alpha&=0.25\\ \beta&=0.25 \end{aligned} \]
>
>   - **训练流程**
>
>     这里只展示第一轮：
>
>     1. A 希望 \(V\) 尽可能小，所以进行**梯度下降**（寻找最小值点）。
>
>        - 求梯度：
>          $$
>          \left.\frac{\partial V}{\partial x}\right|_{(x_0,y_0)}=2x_0=4
>          $$
>
>        - 参数更新：
>          $$
>          x_1=x_0-\alpha\cdot2x_0=2-0.25\times4=1
>          $$
>
>     2. B 希望 \(V\) 尽可能大，所以进行**梯度上升**（寻找最大值点）。
>
>        - 求梯度：
>          $$
>          \left.\frac{\partial V}{\partial y}\right|_{(x_0,y_0)}=-2y_0=-16
>          $$
>
>        - 参数更新：
>          $$
>          y_1=y_0+\beta\cdot(-2y_0)=8+0.25\times(-16)=4
>          $$
>
>     3. 得到第一轮训练结果
>        $$
>        x_1=1,\qquad y_1=4
>        $$
>
>     根据这样的方式训练，我们会最后得到$x$与$y$的最秀值，训练过程如：
>
>     | 训练轮次 \(t\) |    \(x_t\) |    \(y_t\) | \(V(x_t,y_t)\) |
>     | -------------: | ---------: | ---------: | -------------: |
>     |              0 |          2 |          8 |            -60 |
>     |              1 |          1 |          4 |            -15 |
>     |              2 |        0.5 |          2 |          -3.75 |
>     |              3 |       0.25 |          1 |        -0.9375 |
>     |              4 |      0.125 |        0.5 |      -0.234375 |
>     |              5 |     0.0625 |       0.25 |    -0.05859375 |
>     |     \(\vdots\) | \(\vdots\) | \(\vdots\) |     \(\vdots\) |
>     |     \(\infty\) |          0 |          0 |              0 |
>
>   - **训练结果**：
>
>     随着训练不断进行，双方的参数最终收敛到：
>
>     $$
>     x^*=0,\qquad y^*=0
>     $$
>
>     此时目标函数为：
>
>     $$
>     V(x^*,y^*)=0
>     $$
>
>     - 对于 A，固定 B 的参数 \(y^*=0\)，无论如何改变自己的参数 \(x\)，都无法进一步减小目标函数：
>
>       $$
>       V(x,0)=x^2\geq V(0,0)=0
>       $$
>
>     - 对于 B，固定 A 的参数 \(x^*=0\)，无论如何改变自己的参数 \(y\)，都无法进一步增大目标函数：
>
>       $$
>       V(0,y)=-y^2\leq V(0,0)=0
>       $$
>
>     因此：
>
>     $$
>     V(x^*,y)\leq V(x^*,y^*)\leq V(x,y^*)
>     $$
>
>     此时，双方达到了一种**对抗平衡状态**，即任何一方都无法通过单独改变自己的参数来进一步改善自身的优化目标

##### 公式展示

GAN采用 <font color="red">minimax</font> 的方式联合训练。下面公式是 **生成对抗网络（GAN）的 Minimax 优化目标函数**，它描述了生成器（Generator）与判别器（Discriminator）之间的对抗关系。
$$
V(\theta_g,\theta_d)=
\underbrace{
\mathbb{E}_{x\sim p_{\text{data}}}
\left[\log D_{\theta_d}(x)\right]
}_{\text{真实数据对应的部分}}
+
\underbrace{
\mathbb{E}_{z\sim p(z)}
\left[\log\left(1-D_{\theta_d}(G_{\theta_g}(z))\right)\right]
}_{\text{生成数据对应的部分}}
$$
优化目标简写为：
$$
\underbrace{\min_{\theta_g}}_{\text{生成器尝试欺骗判别器}}
\underbrace{\max_{\theta_d}}_{\text{判别器尝试区分真假}} 
V(\theta_g,\theta_d)
$$
其中：

- 生成器$G$ 与 判别器$D$

  |            | 生成器（G）              | 判别器（D）            |
  | ---------- | ------------------------ | ---------------------- |
  | 控制的参数 | \(\theta_g\)             | \(\theta_d\)           |
  | 优化目标   | 最小化目标函数           | 最大化目标函数         |
  | 优化方式   | 梯度下降                 | 梯度上升               |
  | 实际目的   | 生成足以欺骗判别器的数据 | 区分真实数据与生成数据 |

- $x$：真实数据样本，例如一张真实人脸图像
- \(p_{\text{data}}\)：真实数据的概率分布（复杂概率分布）
- $z$：从简单概率分布中采样得到的随机向量
- \(p(z)\)：简单概率分布，例如均匀分布、高斯分布
- \(G_{\theta_g}(z)\)：生成器生成的虚假数据样本
  - \(G_{\theta_g}\)：生成器神经网络
  - \(\theta_g\)：生成器的可学习参数

- \(D_{\theta_d}(x)\)：判别器认为输入 \(x\) 是真实数据的概率
  - \(D_{\theta_d}\)：判别器神经网络
  - \(\theta_d\)：判别器的可学习参数

##### 公式理解

我们应该怎么理解GAN的minimax训练公式呢？

1. 拆解训练公式

   - \[ \mathbb{E}_{x\sim p_{\text{data}}}\log D(x) \]

     - 我们从内向外理解：
       $$
       \underbrace{x\sim p_{\text{data}}}_{\text{采样真实数据}} \quad\xrightarrow{\quad D\quad} \underbrace{D(x)}_{\text{被判断为真实数据的概率}} \quad\xrightarrow{\quad\log\quad} \log D(x)
       $$

     - **为什么要计算数学期望？**

       因为我们不能仅仅要求判别器正确判断某一张真实图像，而是希望判别器在整个真实数据分布上都有良好的判断能力。

       比如说：假设从真实数据分布中采样 \(N\) 个样本：
       $$
       x^{(1)},x^{(2)},\ldots,x^{(N)}\sim p_{\text{data}}
       $$
       那么可以使用样本平均值近似数学期望：
       $$
       \mathbb{E}_{x\sim p_{\text{data}}}\log D(x) \approx \frac{1}{N}\sum_{i=1}^{N}\log D(x^{(i)})
       $$

     - 由于 \(x\) 是真实数据，因此 <font color="red">判别器</font> 希望 \(D(x)\) 尽可能接近 1。

   - \[ \mathbb{E}_{z\sim p(z)}\log(1-D(G(z))) \]

     - 同样从内向外理解：
       $$
       \underbrace{z\sim p(z)}_{\text{采样随机向量}} 
       \xrightarrow{\quad G\quad} 
       \underbrace{G(z)}_{\text{生成虚假数据}} 
       \xrightarrow{\quad D\quad} 
       \underbrace{D(G(z))}_{\text{被判断为真实数据的概率}}
       \xrightarrow{\quad 1-\quad} 
       \underbrace{1-D(G(z))}_{\text{被判断为虚假数据的概率}}
       $$

     - **为什么要计算数学期望**

       因为生成器的输入 \(z\) 是从概率分布 \(p(z)\) 中随机采样得到的，**不同的随机向量 \(z\) 会生成不同的数据，而判别器对不同生成数据的判别结果也可能不同。**

       因此，我们不能仅通过某一个生成样本的判别结果来评价生成器和判别器的整体表现。

     - 对于<font color="red">判别器</font>，希望最大化这一部分，因此希望 \(D(G(z))\) 尽可能接近 0，即**将生成数据判断为虚假数据**。

       对于<font color="red">生成器</font>，希望最小化这一部分，因此希望 \(D(G(z))\) 尽可能接近 1，即**让生成数据被判别器判断为真实数据**。

2. <font color="red">判别器</font> 的优化目标

   - 固定生成器的参数 \(\theta_g\)，只优化判别器的参数 \(\theta_d\)。
     $$
     \max_{\theta_d} \left[ \underbrace{\mathbb{E}_{x\sim p_{\text{data}}} \left[\log D_{\theta_d}(x)\right]}_{\text{真实数据对应的部分}} + \underbrace{\mathbb{E}_{z\sim p(z)} \left[\log\left(1-D_{\theta_d}(G_{\theta_g}(z))\right)\right]}_{\text{生成数据对应的部分}} \right]
     $$

   - 判别器希望同时实现：

     | 输入数据                     | 期望的判别器输出                      | 目的               |
     | ---------------------------- | ------------------------------------- | ------------------ |
     | 真实数据 \(x\)               | \(D_{\theta_d}(x)\to1\)               | 将真实数据判断为真 |
     | 生成数据 \(G_{\theta_g}(z)\) | \(D_{\theta_d}(G_{\theta_g}(z))\to0\) | 将生成数据判断为假 |

   - 由于判别器希望目标函数 \(V(\theta_g,\theta_d)\) 尽可能大，因此进行**梯度上升**。

     - **梯度计算**：
       \[
       \nabla_{\theta_d}V(\theta_g,\theta_d) = \nabla_{\theta_d} \left[ \mathbb{E}_{x\sim p_{\text{data}}} \left[\log D_{\theta_d}(x)\right] + \mathbb{E}_{z\sim p(z)} \left[\log\left(1-D_{\theta_d}(G_{\theta_g}(z))\right)\right] \right]
       \]

     - **参数更新公式**：
       \[
       \theta_d^{(t+1)} = \theta_d^{(t)} + \alpha_d\nabla_{\theta_d}V(\theta_g^{(t)},\theta_d^{(t)})
       \]
       其中，\(\alpha_d\) 为判别器的学习率。

3. <font color="red">生成器</font> 的优化目标

   - 固定判别器的参数 \(\theta_d\)，只优化生成器的参数 \(\theta_g\)。
     \[
     \min_{\theta_g} \left[ \underbrace{\mathbb{E}_{x\sim p_{\text{data}}} \left[\log D_{\theta_d}(x)\right]}_{\text{与生成器参数 }\theta_g\text{ 无关}} + \underbrace{\mathbb{E}_{z\sim p(z)} \left[\log\left(1-D_{\theta_d}(G_{\theta_g}(z))\right)\right]}_{\text{与生成器参数 }\theta_g\text{ 有关}} \right]
     \]
     由于目标函数的第一部分与生成器的参数 \(\theta_g\) 无关，因此对 \(\theta_g\) 求梯度的结果为：
     \[
     \nabla_{\theta_g} \mathbb{E}_{x\sim p_{\text{data}}} \left[\log D_{\theta_d}(x)\right] =0
     \]
     所以生成器的优化目标可以简化为：
     \[
      \min_{\theta_g} \mathbb{E}_{z\sim p(z)} \left[\log\left(1-D_{\theta_d}(G_{\theta_g}(z))\right)\right]
     \]

   - 在 **固定判别器参数 \(\theta_d\)** 的情况下，生成器希望：
     \[
     D_{\theta_d}(G_{\theta_g}(z))\to1
     \]
     即让判别器尽可能将生成的数据判断为真实数据。

   - 由于生成器希望目标函数 \(V(\theta_g,\theta_d)\) 尽可能小，因此进行**梯度下降**。

     - **梯度计算**：
       \[
       \begin{aligned} \nabla_{\theta_g}V(\theta_g,\theta_d) &= \nabla_{\theta_g} \left[ \mathbb{E}_{x\sim p_{\text{data}}} \left[\log D_{\theta_d}(x)\right] + \mathbb{E}_{z\sim p(z)} \left[\log\left(1-D_{\theta_d}(G_{\theta_g}(z))\right)\right] \right] \\ &= \underbrace{\nabla_{\theta_g} \mathbb{E}_{x\sim p_{\text{data}}} \left[\log D_{\theta_d}(x)\right]}_{=0} + \nabla_{\theta_g} \mathbb{E}_{z\sim p(z)} \left[\log\left(1-D_{\theta_d}(G_{\theta_g}(z))\right)\right] \\ &= \nabla_{\theta_g} \mathbb{E}_{z\sim p(z)} \left[\log\left(1-D_{\theta_d}(G_{\theta_g}(z))\right)\right] \end{aligned}
       \]

     - **参数更新公式**（假设先更新判别器，再更新生成器）：
       \[
        \theta_g^{(t+1)} = \theta_g^{(t)} - \alpha_g\nabla_{\theta_g}V(\theta_g^{(t)},\theta_d^{(t+1)})
       \]
       其中，\(\alpha_g\) 为生成器的学习率。



#### 训练过程

##### 流程展示

1. **初始化**：随机初始化生成器的参数 \(\theta_g\) 和判别器的参数 \(\theta_d\)，并分别设置生成器的学习率 \(\alpha_g\) 和判别器的学习率 \(\alpha_d\)。

2. **训练判别器（梯度上升）**：

   > **固定生成器的参数 \(\theta_g\)，只更新判别器的参数 \(\theta_d\)。**

   - **获取真实数据**：从训练数据集中随机采样 \(N\) 个真实数据样本（近似从真实数据分布 \(p_{\text{data}}\) 中采样）。
     $$
     x^{(1)},x^{(2)},\ldots,x^{(N)}
     $$

   - **获取生成数据**：从简单概率分布 \(p(z)\) 中采样 \(N\) 个随机向量。
     $$
     z^{(1)},z^{(2)},\ldots,z^{(N)}
     $$

     将这 \(N\) 个随机向量分别输入生成器，得到 \(N\) 个生成数据样本：

     $$
     G_{\theta_g}(z^{(1)}),G_{\theta_g}(z^{(2)}),\ldots,G_{\theta_g}(z^{(N)})
     $$

   - **前向传播（获取判别结果）**：将真实数据和生成数据分别输入判别器，得到对应的判别结果。

     - 真实数据的判别结果（对于判别器来说越低越好）：

       $$
       D_{\theta_d}(x^{(1)}),D_{\theta_d}(x^{(2)}),\ldots,D_{\theta_d}(x^{(N)})
       $$

     - 生成数据的判别结果（对于判别器来说越高越好）：

       $$
       D_{\theta_d}(G_{\theta_g}(z^{(1)})),\ldots,D_{\theta_d}(G_{\theta_g}(z^{(N)}))
       $$

   - **计算目标函数值**：已知目标函数为：
     $$
     V(\theta_g,\theta_d)=\underbrace{\mathbb{E}_{x\sim p_{\text{data}}}\left[\log D_{\theta_d}(x)\right]}_{\text{真实数据对应的部分}}+\underbrace{\mathbb{E}_{z\sim p(z)}\left[\log(1-D_{\theta_d}(G_{\theta_g}(z)))\right]}_{\text{生成数据对应的部分}}
     $$

     在实际训练中，使用样本平均值近似数学期望，得到本轮训练实际使用的目标函数：

     $$
     \hat{V}(\theta_g,\theta_d)=\underbrace{\frac{1}{N}\sum_{i=1}^{N}\log D_{\theta_d}(x^{(i)})}_{\text{真实数据对应的部分}}+\underbrace{\frac{1}{N}\sum_{i=1}^{N}\log(1-D_{\theta_d}(G_{\theta_g}(z^{(i)})))}_{\text{生成数据对应的部分}}
     $$

   - **反向传播（计算梯度）**：固定生成器的参数 \(\theta_g\)，通过**反向传播**计算 目标函数 \(\hat{V}\) 关于 判别器参数 \(\theta_d\) 的梯度。
     $$
     \nabla_{\theta_d}\hat{V}(\theta_g,\theta_d)
     $$

   - **参数更新**：由于判别器希望目标函数尽可能大，因此通过**梯度上升**更新判别器的参数。
     $$
     \theta_d^{(t+1)}=\theta_d^{(t)}+\alpha_d\nabla_{\theta_d}\hat{V}(\theta_g^{(t)},\theta_d^{(t)})
     $$

     在此过程中，生成器的参数保持不变。

3. **训练生成器（梯度下降）**：

   > **固定判别器的参数 \(\theta_d\)，只更新生成器的参数 \(\theta_g\)。**

   - **获取随机向量**：从简单概率分布 \(p(z)\) 中重新采样 \(N\) 个随机向量。

     $$
     z^{(1)},z^{(2)},\ldots,z^{(N)}
     $$

   - **获取生成数据**：将这 \(N\) 个随机向量分别输入生成器，得到 \(N\) 个生成数据样本。
     $$
     G_{\theta_g}(z^{(1)}),G_{\theta_g}(z^{(2)}),\ldots,G_{\theta_g}(z^{(N)})
     $$

   - **前向传播（获取判别结果）**：将生成数据分别输入判别器，得到对应的判别结果。
  $$
     D_{\theta_d}(G_{\theta_g}(z^{(1)})),\ldots,D_{\theta_d}(G_{\theta_g}(z^{(N)}))
     $$
     
- **计算目标函数值**：已知目标函数为：
     $$
  V(\theta_g,\theta_d)=\underbrace{\mathbb{E}_{x\sim p_{\text{data}}}\left[\log D_{\theta_d}(x)\right]}_{\text{与生成器参数 }\theta_g\text{ 无关}}+\underbrace{\mathbb{E}_{z\sim p(z)}\left[\log(1-D_{\theta_d}(G_{\theta_g}(z)))\right]}_{\text{与生成器参数 }\theta_g\text{ 有关}}
     $$
     
     由于目标函数的第一部分与生成器的参数 \(\theta_g\) 无关，因此对 \(\theta_g\) 求梯度的结果为 0：
  
     $$
  \nabla_{\theta_g}\mathbb{E}_{x\sim p_{\text{data}}}\left[\log D_{\theta_d}(x)\right]=0
     $$
     
     所以，在训练生成器时，只需要考虑目标函数的第二部分：
  
     $$
  V_g(\theta_g,\theta_d)=\mathbb{E}_{z\sim p(z)}\left[\log(1-D_{\theta_d}(G_{\theta_g}(z)))\right]
     $$
     
     在实际训练中，使用样本平均值近似数学期望，得到本轮训练实际使用的目标函数：
  
     $$
  \hat{V}_g(\theta_g,\theta_d)=\frac{1}{N}\sum_{i=1}^{N}\log(1-D_{\theta_d}(G_{\theta_g}(z^{(i)})))
     $$
     
   - **反向传播（计算梯度）**：固定判别器的参数 \(\theta_d\)，通过判别器和生成器进行反向传播，计算目标函数 \(\hat{V}_g\) 关于生成器参数 \(\theta_g\) 的梯度。

     $$
  \nabla_{\theta_g}\hat{V}_g(\theta_g,\theta_d)
     $$
   
     需要注意：虽然判别器的参数 \(\theta_d\) 被固定，但是梯度仍然需要经过判别器反向传播至生成器，只是不更新判别器的参数。

   - **参数更新**：由于生成器希望目标函数尽可能小，因此通过**梯度下降**更新生成器的参数。

     $$
  \theta_g^{(t+1)}=\theta_g^{(t)}-\alpha_g\nabla_{\theta_g}\hat{V}_g(\theta_g^{(t)},\theta_d^{(t+1)})
     $$
   
     其中，\(\theta_d^{(t+1)}\) 为本轮已经更新过的判别器参数。

     在此过程中，判别器的参数保持不变。

4. **交替训练**：

   不断重复上述训练判别器和训练生成器的过程，使双方在相互对抗的过程中不断优化各自的参数。

   每一轮训练的参数更新公式为：

   $$
   \begin{aligned}
   \theta_d^{(t+1)}&=\theta_d^{(t)}+\alpha_d\nabla_{\theta_d}\hat{V}(\theta_g^{(t)},\theta_d^{(t)})\\
   \theta_g^{(t+1)}&=\theta_g^{(t)}-\alpha_g\nabla_{\theta_g}\hat{V}_g(\theta_g^{(t)},\theta_d^{(t+1)})
   \end{aligned}
   $$

   - **判别器**：通过梯度上升不断提高区分真实数据和生成数据的能力。
   - **生成器**：通过梯度下降不断提高生成数据的能力，使生成数据尽可能被判别器判断为真实数据。

5. **理想训练结果**：

   理想情况下，随着训练不断进行，生成器所产生的数据分布 \(p_g(x)\) 逐渐接近真实数据分布 \(p_{\text{data}}(x)\)，最终达到：

   $$
   p_g(x)=p_{\text{data}}(x)
   $$

   此时，即使是最优判别器，也无法区分真实数据和生成数据，其对真实数据和生成数据的判别结果均为：

   $$
   D_{\theta_d^*}(x)=D_{\theta_d^*}(G_{\theta_g^*}(z))=\frac{1}{2}
   $$

   此时双方达到了一种**对抗平衡状态（鞍点）**，共同目标函数的最优值为：

   $$
   V(\theta_g^*,\theta_d^*)=\log\frac{1}{2}+\log\left(1-\frac{1}{2}\right)=-\log4
   $$

   因此，在理想条件下：

   $$
   \min_{\theta_g}\max_{\theta_d}V(\theta_g,\theta_d)=-\log4
   $$

   最终，我们需要的是训练完成后的**生成器**，因为生成器已经学习到了一种从简单概率分布到真实数据分布的映射，可以通过对简单概率分布进行采样来生成新的数据。

   需要注意，实际训练并不保证一定能够达到上述理想的对抗平衡状态。



##### 存在的问题

![gan_minimax_annotated.drawio](./assets/gan_minimax_annotated.drawio.svg)

1. **当生成样本非常糟糕时（常见于训练初期）**：

   实际上直接优化生成器的这个目标函数：
   $$
   \min_{\theta_g} \mathbb{E}_{z\sim p(z)} \left[\log(1-D_{\theta_d}(G_{\theta_g}(z)))\right]
   $$
   并不是很有效。

   这是因为在训练初期，生成器的生成能力较弱，判别器能够轻易识别生成数据，也就是说：
   $$
   \underbrace{z\sim p(z)}_{\text{采样随机向量}} \xrightarrow{\quad G_{\theta_g}\quad} \underbrace{G_{\theta_g}(z)}_{\text{生成虚假数据}} \xrightarrow{\quad D_{\theta_d}\quad} \underbrace{D_{\theta_d}(G_{\theta_g}(z))}_{\text{被判断为真实数据的概率}} \approx0
   $$
   此时，如果判别器使用 Sigmoid 作为输出层的激活函数，反向传播至生成器的梯度可能非常小，导致生成器的参数更新缓慢。

   然而，此时生成器的生成能力较差，恰恰是最需要学习的时候，却只能获得非常微弱的梯度信号。

   > [!NOTE]
   >
   > 也就是说，当生成器的生成能力较差、最需要学习时，**获得的梯度信号反而很弱**。

2. **当生成样本较好，能够欺骗当前判别器时**：

   此时，判别器可能会将生成数据判断为真实数据：

   $$
   D_{\theta_d}(G_{\theta_g}(z))\approx1
   $$

   这时候直接优化生成器的目标函数：

   $$
   \min_{\theta_g}\mathbb{E}_{z\sim p(z)}\left[\log(1-D_{\theta_d}(G_{\theta_g}(z)))\right]
   $$

   相比于生成样本非常糟糕时，生成器能够获得更强的梯度信号，参数更新幅度可能更大。

   然而，此时生成器已经具备了一定的生成能力，相较于生成样本非常糟糕的时候，没有那么迫切地需要改善该样本。

   > [!NOTE]
   >
   > 也就是说，当生成器能够成功欺骗判别器时，反而能够**获得更强的梯度信号**。



##### 改进流程展示

![GAN_generator_loss_comparison.drawio](./assets/GAN_generator_loss_comparison.drawio.svg)

Minimax 目标函数保持不变：
$$
\min_{\theta_g}\max_{\theta_d}\left[\mathbb{E}_{x\thicksim p_{data}}\log D_{\theta_d}(x)+\mathbb{E}_{z\thicksim p(z)}\log(1-D_{\theta_d}(G_{\theta_g}(z)))\right]
$$
交替完成：

- **判别器**保持不变（梯度上升）：
  $$
  \max_{\theta_d}\left[\mathbb{E}_{x\thicksim p_{data}}\log D_{\theta_d}(x)+\mathbb{E}_{z\thicksim p(z)}\log(1-D_{\theta_d}(G_{\theta_g}(z)))\right]
  $$

- 

- **生成器**从梯度下降改为梯度上升：
  $$
  \max_{\theta_g}\mathbb{E}_{z\sim p(z)}\log(D_{\theta_d}(G_{\theta_g}(z)))
  $$



### 使用GAN生成图像

训练结束后，我们可以把判别器删除，只用生成器来生成图片

![image-20261214111925052](./assets/image-20261214111925052.png)

> [!NOTE]
>
> 训练GAN时采样的$z$的分布 要与 使用GAN时采样的$z$的分布 保持一样



### GAN的工作过程

![未命名绘图.drawio](./assets/未命名绘图.drawio-1797219847726-8.svg)

| 图中元素                   | 数学表示                                                     | 含义                         |
| -------------------------- | ------------------------------------------------------------ | ---------------------------- |
| 黑色点状曲线               | \(p_{\text{data}}(x)\)                                       | 真实数据的概率分布           |
| 绿色实线                   | \(p_g(x)\)                                                   | 生成数据的概率分布           |
| 蓝色虚线                   | \(D_{\theta_d}(x)\)                                          | 判别器对输入数据的判别结果   |
| 横轴 \(x\)                 | 数据空间                                                     | 真实数据和生成数据所在的空间 |
| 横轴 \(z\)                 | 隐空间（Latent Space）                                       | 随机向量所在的空间           |
| 从 \(z\) 指向 \(x\) 的箭头 | \(\underbrace{z\sim p(z)}_{\text{简单概率分布}}\xrightarrow{\quad G_{\theta_g}\quad}\underbrace{x=G_{\theta_g}(z)}_{\text{生成数据，服从 }p_g}\) | 生成器所学习的映射关系       |

> [!NOTE]
>
> 黑色曲线和绿色曲线表示**概率密度**
>
> 蓝色曲线表示判别器的**输出概率**

整个训练过程可以概括为：

$$
\underbrace{p_g(x)\neq p_{\text{data}}(x)}_{\text{初始状态}}
\xrightarrow{\quad\text{Minimax 交替训练}\quad}
\underbrace{p_g(x)\approx p_{\text{data}}(x)}_{\text{逐渐接近}}
\xrightarrow{\quad\text{理想收敛}\quad}
\underbrace{p_g(x)=p_{\text{data}}(x)}_{\text{对抗平衡}}
$$



#### 训练初期

此时，生成器和判别器都尚未充分训练。

- **生成器：**

  绿色曲线与黑色曲线存在明显差异：

  $$
  p_g(x)\neq p_{\text{data}}(x)
  $$

  说明生成器尚未学习到合适的映射关系，生成的数据分布与真实数据分布存在较大差异。

- **判别器：**

  蓝色虚线呈现不规则的波动，说明判别器还没有学习到如何有效区分真实数据和生成数据。

此时双方都需要进行训练。



#### 训练判别器（梯度上升）

> **固定生成器的参数 \(\theta_g\)，只更新判别器的参数 \(\theta_d\)。**

- 判别器的优化目标为：

  $$
  \max_{\theta_d}\left[
  \mathbb{E}_{x\sim p_{\text{data}}}
  \left[\log D_{\theta_d}(x)\right]
  +
  \mathbb{E}_{z\sim p(z)}
  \left[\log(1-D_{\theta_d}(G_{\theta_g}(z)))\right]
  \right]
  $$

- 观察图 (a) 到图 (b) 的变化：

  | 图中元素                     | 变化情况 |
  | ---------------------------- | -------- |
  | 黑色曲线（真实数据分布）     | 不变     |
  | 绿色曲线（生成数据分布）     | 不变     |
  | 蓝色曲线（判别器）           | 发生变化 |
  | 下方箭头（生成器的映射关系） | 不变     |

  经过训练后，判别器能够更好地区分真实数据与生成数据。

- 在真实数据占主导的区域，判别器输出较大；在生成数据占主导的区域，判别器输出较小。



#### 训练生成器（梯度下降）

> **固定判别器的参数 \(\theta_d\)，只更新生成器的参数 \(\theta_g\)。**

- 生成器原始的优化目标为：

  $$
  \min_{\theta_g}
  \mathbb{E}_{z\sim p(z)}
  \left[\log(1-D_{\theta_d}(G_{\theta_g}(z)))\right]
  $$


- 观察图 (b) 到图 (c) 的变化：

  | 图中元素                     | 变化情况           |
  | ---------------------------- | ------------------ |
  | 黑色曲线（真实数据分布）     | 不变               |
  | 绿色曲线（生成数据分布）     | 向真实数据分布靠近 |
  | 蓝色曲线（判别器）           | 不变               |
  | 下方箭头（生成器的映射关系） | 发生变化           |


- 由于生成器希望生成数据被判别器判断为真实数据，因此生成器会通过梯度下降调整自身参数，改变映射关系：

  $$
  G_{\theta_g^{(t)}}(z)
  \xrightarrow{\text{更新生成器参数}}
  G_{\theta_g^{(t+1)}}(z)
  $$

  在图中，生成数据逐渐向判别器输出概率较高的区域集中，使得绿色曲线逐渐接近黑色曲线。

**生成器参数的更新，本质上是在改变生成器的映射关系，从而间接改变生成数据的概率分布。**



#### 达到对抗平衡状态

- 经过多轮交替训练，在理想情况下，生成数据分布与真实数据分布完全一致：

  $$
  \boxed{p_g(x)=p_{\text{data}}(x)}
  $$

  因此，图中的绿色曲线与黑色曲线完全重合。

- 此时，对于最优判别器：

  $$
  D_{\theta_d^*}(x)=\frac{p_{\text{data}}(x)}{p_{\text{data}}(x)+p_g(x)}=\frac{p_{\text{data}}(x)}{2p_{\text{data}}(x)}=\frac{1}{2}
  $$

  所以图 (d) 中的蓝色虚线变成了一条水平直线：

  $$
  D_{\theta_d^*}(x)=0.5
  $$

  这意味着，在数据分布所覆盖的区域，即使是最优判别器，也无法区分**真实数据**和**生成数据**。

  此时双方达到理想的**对抗平衡状态（鞍点）**。




### GAN总结

- 不需要显示的密度函数定义

- 用了游戏理论方法：利用2个玩家的博弈，来学习训练数据的分布。

- 优点:

  - 优雅, 目前最好的生成效果

- 缺点:

  - 很难训练，非常不稳定

  - 无法计算出样本或者隐变量的概率，如 \(p_g(x)\)

    因为GAN能够做的是从简单概率分布到复杂概率分布的映射：\[ \underbrace{z\sim p(z)}_{\text{简单、已知的分布}} \xrightarrow{\quad G_{\theta_g}\quad} \underbrace{x=G_{\theta_g}(z)}_{\text{生成数据，服从 }p_g(x)} \]

    假设生成器已经学习到了人脸图像的概率分布，现在给定一张人脸图像 \(x\)，我们希望知道：\[ p_g(x)=\ ? \]，也就是这张人脸图像在生成数据分布中出现的可能性有多大（对于连续型数据，更准确地说是概率密度）。

    但是 GAN 的生成器只是一个映射函数：\[ x=G_{\theta_g}(z) \]

    它能够根据随机向量生成图像，却没有直接提供计算概率密度 \(p_g(x)\) 的方法。

- 领域热点:

  - 更好的损失函数, 更稳定的训练方法 (Wasserstein GAN, LSGAN等等)

  - 条件GANs（Conditional GANs）, 将 GANs 应用于多种任务。


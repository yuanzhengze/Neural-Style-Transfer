==============================================================
基于深度卷积特征的神经风格迁移（Neural Style Transfer）
学号：2312277      姓名：袁正泽      课程：计算机视觉
==============================================================

一、项目简介
------------------------------------------------------------
本项目复现并实现了 Gatys 等人 (CVPR 2016) 的神经风格迁移方法：
以预训练 VGG19 的深度特征表示图像，将内容损失定义为高层特征图的
均方误差、风格损失定义为多层特征 Gram 矩阵的均方误差，辅以总变差
(TV) 正则，通过 L-BFGS 直接优化输入图像，使其同时匹配内容图的内容
与风格图（名画）的风格。全部在 CPU 上运行。

二、运行环境
------------------------------------------------------------
  Python 3.8+
  依赖见 requirements.txt：
      pip install -r requirements.txt
  其中 torch / torchvision 建议安装 CPU 版：
      pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  首次运行会自动联网下载 VGG19 预训练权重(约 548MB)。

三、运行方式
------------------------------------------------------------
  在本目录下执行：
      python main.py
  程序会依次完成主结果与 7 组实验，把所有结果图保存到 results/。
  CPU 上完整运行约 10~15 分钟（主结果每张约 2 分钟）。

四、文件说明
------------------------------------------------------------
  报告.md            实验报告（首页含学号与姓名）
  nst.py             核心实现：VGG19 特征提取 / 内容损失 / Gram 风格
                     损失 / TV 正则 / L-BFGS 优化主流程
  main.py            实验主程序（生成报告所用全部图）
  requirements.txt   依赖清单
  readme.txt         本说明文件
  images/            素材图：
      content_tubingen.jpg   内容图（蒂宾根实景）
      content_bridge.jpg     内容图（金门大桥）
      content_falls.jpg      内容图（瀑布）
      content_cat.jpg        内容图（猫）
      style_starry.jpg       梵高《星空》
      style_wave.jpg         北斋《神奈川冲浪里》
      style_kandinsky.jpg    康定斯基《构成第七号》
  results/           运行后生成的结果图：
      fig_main.png            主结果：内容 x 三种风格
      fig_weight.png          风格/内容权重比的影响
      fig_layers.png          不同 VGG 层对风格的影响
      fig_init.png            初始化方式(内容图 vs 噪声)的影响
      fig_pool.png            平均池化 vs 最大池化
      fig_loss.png            损失收敛曲线
      fig_multi_content.png   同一风格迁移到多张内容图(泛化性)
      fig_style_interp.png    两种风格之间的插值过渡
      out_*.png               三种风格的单独迁移结果原图

五、数据来源
------------------------------------------------------------
  内容图与风格名画均取自 Wikimedia Commons 的公共版权图像。

六、备注
------------------------------------------------------------
  报告以 报告.md 形式提交，可用 Typora / VS Code / Pandoc 等工具
  导出为 PDF，导出后首页即包含学号与姓名。
==============================================================

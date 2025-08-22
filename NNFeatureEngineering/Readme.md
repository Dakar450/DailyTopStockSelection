### 依赖包
- utlis.py<br>
class DataLoader: 作用是读取及合并，处理数据； ***设置输入路径等***<br>
- TimeSplit.py<br>
class TimeSplit: 作用是分割测试集和训练集，验证集(仅在Period k-fold时分割验证集), 训练Batch
- CustomLoss.py<br>
def exp_weight_rmse_loss: exp(\alpha * pred) weight rmse损失函数，输出梯度和hessain，用于造树<br>
def weighted_rmse_eval: exp(\alpha * pred) weight rmse损失函数, 输出损失函数数值，用于早停评估feval<br>
def compute_wpcc: ret weighted wpcc, 用于验证集寻参<br>
def comput_predwpcc: pred weighted wpcc, 用于验证集寻参<br>
- MLP_Block.py<br>
一阶段和二阶段用MLP进行训练提取特征的部分<br>
- main.py<br>
一阶段特征构造主要接口， 输出多个特征；***设置输出路径，cpu限制，gpu指定***<br>
- FeatureAnalysisMain.py<br>
一阶段特征构造分析窗口，包括分析Train&Val， Test的每期corr和ic的mean&std；
- SecondStageTrainMain.py<br>
二阶段模型训练窗口， 输出单一信号；
- config.json<br>
输入固定参数；***设置输入路径等***<br>
- run_main.sh<br>
模型运行,***设置环境路径***<br>

### 模型介绍
模型对每日划分训练集和验证集，可以选择sequential或者shuffle，shuffle即将日期打乱，两年窗口的经验这一框架会好一些
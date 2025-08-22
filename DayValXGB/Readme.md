### 依赖包
- utlis.py<br>
class DataLoader: 作用是读取及合并，处理数据； ***设置输入路径等***<br>
- TimeSplit.py<br>
class TimeSplit: 作用是分割测试集和训练集，验证集(仅在Period k-fold时分割验证集)
- BuyStrategy.py<br>
class BuyStrategy：在模型运行后简单回测，包括greedy，equal，liquid weight equal几种方法
- custome_loss.py<br>
def exp_weight_rmse_loss: exp(\alpha * pred) weight rmse损失函数，输出梯度和hessain，用于造树<br>
def weighted_rmse_eval: exp(\alpha * pred) weight rmse损失函数, 输出损失函数数值，用于早停评估feval<br>
def compute_wpcc: ret weighted wpcc, 用于验证集寻参<br>
def comput_predwpcc: pred weighted wpcc, 用于验证集寻参<br>
- XGBoost.py<br>
class XGBoostModel: 用于XGBoostModel训练，预测，其中all_train的框架有只全量训练的函数<br>
- tunner.py<br>
class tunner: 用于调参, 先随机寻参，再按TPESampler更新<br>
- main.py<br>
主要接口，以季度为单位并行训练；***设置输出路径，cpu限制，gpu指定***<br>
- Bagging_main.py<br>
与main类似，但是这里对每个low corr set集合都跑一遍，不过仅对第一个set调参；***设置输出路径，cpu限制，gpu指定***<br>
- config.json<br>
输入参数，包括模型机制，寻参范围，固定参数，默认参数；***设置输入路径等***<br>
- run_main.sh<br>
模型运行,***设置环境路径***<br>

### 模型介绍
模型对每日划分训练集和验证集，可以选择sequential或者shuffle，shuffle即将日期打乱，两年窗口的经验这一框架会好一些
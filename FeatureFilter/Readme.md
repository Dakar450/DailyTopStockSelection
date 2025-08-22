- FacCorrCalcMain.py<br>
计算每日因子间的spearman corr； 
- TimeSplit.py<br>
class TimeSplit: 此处用此方法分割训练集窗口；
- FacNanFilterMain.py<br>
根据训练集窗口分割的训练集得到Nan比率小于阈值的每季度因子名json；
- FacICCalcNDCG.py<br>
Calc Pearson Corr(fac rank, ret) & Top 20% bins freq;
- ICCalcMain.py<br>
Calc Pearson IC, Spearman IC, bin mean ret Gap<br>
- TimeSeriesFacMain.py<br>
用于找有时序信息的因子，用到的指标是lag1 ic p-value， MA3 & MA5 p-value<br>
- LowCorrBaggingMain.py<br>
每个季度选尽可能覆盖较多因子的low corr集合；
- FacSelectMain.py<br>
i. Set1(Pearson): 每天计算因子的截面pearson ic，得到信源窗口的其与0的Zero p-value，并将该窗口分为四个半年，ANOVA计算其稳定性的Stable p-value；选取Zero p-value最小的50%且Stable p-value大于0.1的；
ii. Set2(Spearman): 每天计算因子截面spearman ic，与set1同样方法选一个因子集合；
iii. Set3(Nonlinear): 用因子每天对股票rank，并将其分成五组，计算各组两两之间的收益差，对一个因子，选取p-value最小的收益差组合，再选取其中收益差Zero p-value小于0.01且ANOVA大于0.1的
iv. Union&GreedyLowCorr: 取以上三个集合的并集，其中每个因子有以上三个p-value，将其分别排序，对每个因子取三个指标的rank的最小值，然后以此为指标贪心选low corr集合；
- NDCGFacSelectMain.py<br>
计算pearson(facRank, ret)作为线性性能，计算其训练窗口内的p-value，以及分成四个子窗口ANOVA 得到的stable p-value；统计每日每个因子五个bins的top 20%股票的freq，选取训练窗口内freq最高的bin，计算其p-value以及同样框架的stable p-value；再根据min(linear p-value rank, non-linear p-value rank)得到因子性能指标，卡相关性贪心筛选；
- run_main.sh<br>
模型运行,***设置环境路径***<br>
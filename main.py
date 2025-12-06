import numpy as np
import scipy.io as sio
import time
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, roc_curve, auc
from sklearn.preprocessing import label_binarize
from itertools import cycle


plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False    


def load_and_preprocess_data():
    """加载.mat格式数据集并完成预处理（归一化+格式转换）"""
    train_images = sio.loadmat(r"D:\python代码\手写数字识别\.venv\train_images.mat")['train_images']
    train_labels = sio.loadmat(r"D:\python代码\手写数字识别\.venv\train_labels.mat")['train_labels1'].flatten()
    test_images = sio.loadmat(r"D:\python代码\手写数字识别\.venv\test_images.mat")['test_images']
    test_labels = sio.loadmat(r"D:\python代码\手写数字识别\.venv\test_labels.mat")['test_labels1'].flatten()

    if train_images.shape[0] != 28:  
        n_train = train_images.shape[0]
        n_test = test_images.shape[0]
        train_mat = train_images.reshape(n_train, 28*28) 
        test_mat = test_images.reshape(n_test, 28*28)      
    else: 
        n_train = train_images.shape[2]
        n_test = test_images.shape[2]
        train_mat = train_images.transpose(2, 0, 1).reshape(n_train, 28*28)
        test_mat = test_images.transpose(2, 0, 1).reshape(n_test, 28*28)

    scaler = StandardScaler()
    train_mat_scaled = scaler.fit_transform(train_mat)
    test_mat_scaled = scaler.transform(test_mat)

    print(f"数据预处理完成：")
    print(f"训练集：{train_mat_scaled.shape}，测试集：{test_mat_scaled.shape}")
    print(f"标签类别：{np.unique(train_labels)}")
    return train_mat_scaled, train_labels, test_mat_scaled, test_labels

# PCA降维
def pca_dimensionality_reduction(train_mat, test_mat, n_components=36):
    """PCA降维（论文最优参数n_components=36）"""
    start_time = time.time()
    pca = PCA(n_components=n_components, random_state=42)
    train_mat_pca = pca.fit_transform(train_mat)
    test_mat_pca = pca.transform(test_mat)
    pca_time = time.time() - start_time
    print(f"\nPCA降维完成：")
    print(f"降维前维度：{train_mat.shape[1]} → 降维后维度：{n_components}")
    print(f"PCA降维耗时：{pca_time:.4f}秒")
    return train_mat_pca, test_mat_pca, pca_time

# 分类模型定义
def build_models():
    """构建4种分类模型（需支持predict_proba）"""
    models = {
        "K-邻近算法": KNeighborsClassifier(n_neighbors=3, metric='euclidean'),
        "决策树ID3算法": DecisionTreeClassifier(criterion='entropy', random_state=42),
        "SVC分类模型": SVC(gamma=0.001, probability=True, random_state=42),
        "集成学习": VotingClassifier(
            estimators=[
                ('决策树', DecisionTreeClassifier(criterion='entropy', random_state=42)),
                ('SVC', SVC(gamma=0.001, probability=True, random_state=42))
            ],
            voting='soft',  
            weights=[1.8, 1]  
        )
    }
    return models

# 模型训练与评估
def train_and_evaluate(models, train_data, train_label, test_data, test_label, model_name):
    """训练模型并返回准确率、耗时、预测概率"""
    start_time = time.time()
    model = models[model_name]
    model.fit(train_data, train_label)  
    train_time = time.time() - start_time
    y_pred = model.predict(test_data)
    y_score = model.predict_proba(test_data)  
    accuracy = accuracy_score(test_label, y_pred)  
    return accuracy, train_time, y_pred, y_score

# 绘制准确率对比图
def plot_accuracy_comparison(results):
    """绘制不同算法在降维前/后的准确率对比柱状图"""
    model_names = list(build_models().keys())
    acc_before_pca = [res['准确率'] for res in results if res['数据状态'] == '降维前']
    acc_after_pca = [res['准确率'] for res in results if res['数据状态'] == '降维后']

    x = np.arange(len(model_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(12, 8))
    rects1 = ax.bar(x - width/2, acc_before_pca, width, label='降维前', color='#1f77b4')
    rects2 = ax.bar(x + width/2, acc_after_pca, width, label='降维后', color='#ff7f0e')

    ax.set_xlabel('分类算法', fontsize=12)
    ax.set_ylabel('准确率 (ACC)', fontsize=12)
    ax.set_title('不同分类算法在PCA降维前/后的准确率对比', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=10)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.05)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.4f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)
    autolabel(rects1)
    autolabel(rects2)

    fig.tight_layout()
    plt.savefig('算法准确率对比图.png', dpi=300, bbox_inches='tight')
    plt.show()

# 绘制多分类ROC曲线
def plot_multiclass_roc(results, test_labels, n_classes=10):
    
    y_test = label_binarize(test_labels, classes=range(n_classes))
    
    results_before = [res for res in results if res['数据状态'] == '降维前']
    results_after = [res for res in results if res['数据状态'] == '降维后']
    model_names = [res['模型'] for res in results_before]

    colors = cycle(['blue', 'red', 'green', 'purple'])
    linestyles = cycle(['-', '--', '-.', ':'])

    fig1, ax1 = plt.subplots(figsize=(10, 8))
    ax1.plot([0, 1], [0, 1], 'k--', lw=2, label='随机猜测')
    for (res, color, ls) in zip(results_before, colors, linestyles):
        model_name = res['模型']
        y_score = res['预测概率']
        

        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_test[:, i], y_score[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        fpr["micro"], tpr["micro"], _ = roc_curve(y_test.ravel(), y_score.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

        ax1.plot(fpr["micro"], tpr["micro"], color=color, linestyle=ls, lw=2,
                 label=f'{model_name} (AUC = {roc_auc["micro"]:.4f})')

    ax1.set_xlabel('假正例率 (FPR)', fontsize=12)
    ax1.set_ylabel('真正例率 (TPR)', fontsize=12)
    ax1.set_title('PCA降维前 各算法多分类ROC曲线（微平均）', fontsize=14, fontweight='bold')
    ax1.legend(loc="lower right", fontsize=10)
    ax1.grid(alpha=0.3)
    fig1.tight_layout()
    plt.savefig('降维前ROC曲线.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 绘制降维后ROC曲线
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    ax2.plot([0, 1], [0, 1], 'k--', lw=2, label='随机猜测')
    colors = cycle(['blue', 'red', 'green', 'purple'])
    linestyles = cycle(['-', '--', '-.', ':'])
    for (res, color, ls) in zip(results_after, colors, linestyles):
        model_name = res['模型']
        y_score = res['预测概率']
        
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_test[:, i], y_score[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        fpr["micro"], tpr["micro"], _ = roc_curve(y_test.ravel(), y_score.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

        ax2.plot(fpr["micro"], tpr["micro"], color=color, linestyle=ls, lw=2,
                 label=f'{model_name} (AUC = {roc_auc["micro"]:.4f})')

    ax2.set_xlabel('假正例率 (FPR)', fontsize=12)
    ax2.set_ylabel('真正例率 (TPR)', fontsize=12)
    ax2.set_title('PCA降维后 各算法多分类ROC曲线（微平均）', fontsize=14, fontweight='bold')
    ax2.legend(loc="lower right", fontsize=10)
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    plt.savefig('降维后ROC曲线.png', dpi=300, bbox_inches='tight')
    plt.show()

# 主程序
if __name__ == "__main__":

    train_mat, train_labels, test_mat, test_labels = load_and_preprocess_data()
    train_mat_pca, test_mat_pca, pca_time = pca_dimensionality_reduction(train_mat, test_mat)
    models = build_models()
    
    results = []
    data_configs = [
        ("降维前", train_mat, test_mat),
        ("降维后", train_mat_pca, test_mat_pca)
    ]
    
    print("\n" + "="*60)
    print("模型训练与评估结果")
    print("="*60)
    
    for data_name, train_data, test_data in data_configs:
        print(f"\n【{data_name}】")
        print("-"*40)
        for model_name in models.keys():
            acc, t_time, y_pred, y_score = train_and_evaluate(models, train_data, train_labels, test_data, test_labels, model_name)
            results.append({
                "数据状态": data_name,
                "模型": model_name,
                "准确率": acc,
                "训练耗时": t_time,
                "预测概率": y_score 
            })
            print(f"{model_name:12s} | 准确率：{acc:.4f} | 耗时：{t_time:.4f}秒")
    
    # 输出最优结果
    print("\n" + "="*60)
    print("最优模型推荐")
    print("="*60)
    sorted_results = sorted(results, key=lambda x: x["准确率"], reverse=True)[:3]
    for i, res in enumerate(sorted_results, 1):
        print(f"{i}. {res['数据状态']} {res['模型']}")
        print(f"   准确率：{res['准确率']:.4f} | 训练耗时：{res['训练耗时']:.4f}秒")

    
    # 绘制准确率对比图
    print("\n绘制准确率对比图...")
    plot_accuracy_comparison(results)
    print("准确率对比图已保存为：算法准确率对比图.png")

    # 绘制ROC曲线
    print("\n绘制ROC曲线...")
    plot_multiclass_roc(results, test_labels, n_classes=10)
    print("ROC曲线已保存为：降维前ROC曲线.png、降维后ROC曲线.png")
import warnings
import subprocess
import json
import sys
warnings.filterwarnings('ignore')

import os
os.environ['KERAS_BACKEND']='tensorflow'
import random
import keras
import numpy as np
from utils import *
from CSLS import *
import tensorflow as tf
import keras.backend as K
from keras.layers import *
from layer import TNR_GraphAttention
import time

# 主函数
def main():
    # 设置参数
    gpu = '0'
    data = 'GeoAlignHITL1/GEOAlign-1k'
    seed = 200
    dropout = 0.3
    depth = 2
    gamma = 3
    lr = 0.005
    dim = 100

    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)

    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True
    sess = tf.Session(config=config)

    datadir = 'data/' + data + '/'
    train_pair, dev_pair, adj_matrix, r_index, r_val, coo_index, adj_features, rel_features, coo_features = load_data(
        datadir, train_ratio=seed)

    adj_matrix = np.stack(adj_matrix.nonzero(), axis=1)
    rel_matrix, rel_val = np.stack(rel_features.nonzero(), axis=1), rel_features.data
    ent_matrix, ent_val = np.stack(adj_features.nonzero(), axis=1), adj_features.data
    coo_matrix, coo_val = np.stack(coo_features.nonzero(), axis=1), coo_features.data

    node_size = adj_features.shape[0]
    rel_size = rel_features.shape[1]
    coo_size = coo_features.shape[1]
    quadruples_size = len(adj_matrix)
    batch_size = node_size
    quadruples_1_path = "data/GeoAlignHITL1/GEOAlign-1k/quadruples_1"
    quadruples_2_path = "data/GeoAlignHITL1/GEOAlign-1k/quadruples_2"
    coord_file_path = "data/GeoAlignHITL1/GEOAlign-1k/coord_id"

    def build_entity_coord_mappings(quadruples_1_path, quadruples_2_path, coord_file_path):
        """
        分别构建两个实体ID与坐标值的一一对应映射（使用 Python 字典）。
        :param quadruples_1_path: 第一个四元组文件路径
        :param quadruples_2_path: 第二个四元组文件路径
        :param coord_file_path: 坐标文件路径
        :return: 两个字典 ({实体ID: (纬度, 经度)}, {实体ID: (纬度, 经度)})
        """
        coord_to_value = {}

        # 加载坐标文件
        with open(coord_file_path, 'r', encoding='utf-8-sig') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 3:
                    coord_id = int(parts[0])
                    lat, lon = float(parts[1]), float(parts[2])
                    coord_to_value[coord_id] = (lat, lon)

        def process_quadruples(quadruples_path):
            """
            处理单个四元组文件，构建实体ID到坐标值的映射（Python 字典）。
            :param quadruples_path: 四元组文件路径
            :return: 一个字典 {实体ID: (纬度, 经度)}
            """
            entity_to_coord = {}
            with open(quadruples_path, 'r', encoding='utf-8-sig') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 4:
                        entity_id = int(parts[0])
                        coord_id = int(parts[3])
                        if entity_id not in entity_to_coord and coord_id in coord_to_value:
                            entity_to_coord[entity_id] = coord_to_value[coord_id]
            return entity_to_coord

        # 分别处理两个四元组文件
        entity_to_coord_1 = process_quadruples(quadruples_1_path)
        entity_to_coord_2 = process_quadruples(quadruples_2_path)

        return entity_to_coord_1, entity_to_coord_2

    # 读取文件并构建字典
    entity_coord_mapping_1, entity_coord_mapping_2 = build_entity_coord_mappings(quadruples_1_path, quadruples_2_path, coord_file_path)
    entity_coord_mapping = {**entity_coord_mapping_1, **entity_coord_mapping_2}

    with open("data/GeoAlignHITL1/GEOAlign-1k/entity_coord_mapping.txt", "w") as f:
        for entity_id, coord in entity_coord_mapping.items():
            f.write(f"实体 ID: {entity_id}, 坐标: {coord}\n")
    print("字典已保存到 entity_coord_mapping.txt")

    # 经纬度计算函数
    def radians(degrees):
        return degrees * (np.pi / 180)

    def haversine_distance(coord1, coord2):
        R = 6371  # 地球半径（单位：公里）
        lat1, lon1 = radians(coord1[:, 0]), radians(coord1[:, 1])
        lat2, lon2 = radians(coord2[:, 0]), radians(coord2[:, 1])

        delta_lat = lat2 - lat1
        delta_lon = lon2 - lon1

        a = np.sin(delta_lat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2.0) ** 2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

        return R * c

    # 经纬度查找函数
    def get_coordinates(entity_ids, entity_to_coord):
        """
        使用 Python 字典查找实体的纬度和经度。
        :param entity_ids: 实体 ID 列表
        :param entity_to_coord: Python 字典 {实体ID: (纬度, 经度)}
        :return: NumPy 数组 (N, 2)，包含纬度和经度
        """
        coords = []
        for eid in entity_ids:
            coord = entity_to_coord.get(eid, (np.nan, np.nan))
            # if np.isnan(coord[0]) or np.isnan(coord[1]):
            #     print(f"未找到 ID: {eid}, 坐标: {coord}")  # 逐行输出未找到的 ID
            coords.append(coord)
        return np.array(coords)

    def D_loss(train_set):
        """
        计算地理损失
        :param train_set: (N, 4) NumPy 数组，每一行代表 (l, r, fl, fr)
        :return: 计算得到的损失值
        """
        l, r, fl, fr = train_set[:, 0], train_set[:, 1], train_set[:, 2], train_set[:, 3]

        # 查找经纬度
        coords_l = get_coordinates(l, entity_coord_mapping_1)
        coords_r = get_coordinates(r, entity_coord_mapping_2)
        coords_fl = get_coordinates(fl, entity_coord_mapping)
        coords_fr = get_coordinates(fr, entity_coord_mapping)
        # print("coords_l:\n", coords_l)
        # print("coords_r:\n", coords_r)
        # print("coords_fl:\n", coords_fl)
        # print("coords_fr:\n", coords_fr)

        # 计算 coords_l 和 coords_fl 的有效数据掩码
        valid_mask_l_fl = np.isfinite(coords_l).all(axis=1) & np.isfinite(coords_fl).all(axis=1)
        valid_mask_r_fr = np.isfinite(coords_r).all(axis=1) & np.isfinite(coords_fr).all(axis=1)

        # 计算地理损失时，分别计算两个部分，并相加
        geo_loss = 0.0
        count = 0

        if np.any(valid_mask_l_fl):  # 确保至少有一个有效值
            geo_loss += np.sum(haversine_distance(coords_l[valid_mask_l_fl], coords_fl[valid_mask_l_fl]))
            count += valid_mask_l_fl.sum()  # 记录有效数量

        if np.any(valid_mask_r_fr):  # 确保至少有一个有效值
            geo_loss += np.sum(haversine_distance(coords_r[valid_mask_r_fr], coords_fr[valid_mask_r_fr]))
            count += valid_mask_r_fr.sum()  # 记录有效数量

        # 计算平均损失，避免除 0 错误
        return geo_loss / count /10000 if count > 0 else 1

    class TokenEmbedding(keras.layers.Embedding):
        """Embedding layer with weights returned."""
        def compute_output_shape(self, input_shape):
            return self.input_dim, self.output_dim

        def compute_mask(self, inputs, mask=None):
            return None

        def call(self, inputs):
            return self.embeddings

    def get_embedding():
        inputs = [adj_matrix, r_index, r_val, rel_matrix, ent_matrix, coo_index, coo_matrix]
        inputs = [np.expand_dims(item, axis=0) for item in inputs]
        return get_emb.predict_on_batch(inputs)

    def test(wrank=None):
        vec = get_embedding()
        return get_hits(vec, dev_pair, wrank=wrank)

    def redirect_output_to_file(filename, mode='a'):
        sys.stdout = open(filename, mode, encoding='utf-8')  # 重定向 print 输出到文件

    def reset_output():
        sys.stdout.close()  # 关闭文件输出
        sys.stdout = sys.__stdout__  # 恢复标准输出到控制台

    def CSLS_test(thread_number=8, csls=10, accurate=True):
        redirect_output_to_file('data/GeoAlignHITL1/GEOAlign-1k/csls_output.txt', mode='a')  # 将 print 输出重定向到文件
        print("\n--- New CLSC Test Output ---\n")
        vec = get_embedding()
        Lvec = np.array([vec[e1] for e1, e2 in dev_pair])
        Rvec = np.array([vec[e2] for e1, e2 in dev_pair])
        Lvec = Lvec / np.linalg.norm(Lvec, axis=-1, keepdims=True)
        Rvec = Rvec / np.linalg.norm(Rvec, axis=-1, keepdims=True)
        eval_alignment_by_sim_mat(Lvec, Rvec, [1, 5, 10, 50], thread_number, csls=csls, accurate=accurate)
        reset_output()  # 恢复标准输出
        return None

    def get_train_set(batch_size=batch_size):
        negative_ratio = batch_size // len(train_pair) + 1
        # 打印 train_pair 和元素个数
        # print("Train pairs:")
        # print(train_pair)
        # print(f"Number of elements in train_pair: {len(train_pair)}")
        train_set = np.reshape(np.repeat(np.expand_dims(train_pair, axis=0), axis=0, repeats=negative_ratio),
                               newshape=(-1, 2))
        np.random.shuffle(train_set)
        train_set = train_set[:batch_size]
        train_set = np.concatenate([train_set, np.random.randint(0, node_size, train_set.shape)], axis=-1)

        # print(f"Number of rows in train_set: {train_set.shape[0]}")

        return train_set

    def get_train_set_from_gan(batch_size=batch_size):
        # 运行 gan_train.py
        try:
            subprocess.run(["python", "gan_train.py"], check=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"运行 gan_train.py 时出错：{e}")

        # 读取 all_samples.json
        output_file = "data/GeoAlignHITL1/GEOAlign-1k/all_samples.json"
        try:
            with open(output_file, "r") as f:
                all_samples = json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"{output_file} 文件未找到，请检查 gan_train.py 是否正确生成该文件。")

        #检查样本数量是否足够
        if len(all_samples) < batch_size:
            print(f"当前样本数量不足 {batch_size}，仅有 {len(all_samples)} 个样本。")
            missing_count = batch_size - len(all_samples)
            additional_samples = get_train_set(batch_size=missing_count)
            train_set = np.concatenate([np.array(all_samples), additional_samples], axis=0)
            train_set = np.array(train_set[-batch_size:])
        else:
            # 返回最后 batch_size 个样本
            train_set = np.array(all_samples[-batch_size:])
        return train_set

    # def get_train_set_from_generated(batch_size=batch_size):
    #     # 读取 generated_samples.txt 文件
    #     train_set = []
    #     with open("data/GeoAlignHITL1/GEOAlign-1k/generated_samples.txt", 'r') as file:
    #         for line in file:
    #             # 去掉换行符并解析四元组
    #             line = line.strip().strip('()')  # 去掉括号
    #             parts = list(map(int, line.split(',')))  # 将逗号分隔的值转换为整数
    #             train_set.append(parts)
    #
    #     # 转换为 numpy 数组
    #     train_set = np.array(train_set)
    #     #print(f"shape: {train_set.shape}")
    #
    #     # 只截取最后 batch_size 个样本
    #     train_set = train_set[-batch_size:]
    #
    #     # 打印行数
    #    #print(f"Number of rows in train_set: {train_set.shape[0]}")
    #
    #     return train_set

    def get_trgat(node_size, rel_size, coo_size, node_hidden, rel_hidden, coo_hidden, quadruples_size, n_attn_heads=2,
                  dropout_rate=0, gamma=3, lr=0.005, depth=2):
        adj_input = Input(shape=(None, 2))
        index_input = Input(shape=(None, 2), dtype='int64')
        val_input = Input(shape=(None,))
        rel_adj = Input(shape=(None, 2))
        ent_adj = Input(shape=(None, 2))
        t_index_input = Input(shape=(None, 2), dtype='int64')
        coo_adj = Input(shape=(None, 2))

        ent_emb = TokenEmbedding(node_size, node_hidden, trainable=True)(val_input)
        rel_emb = TokenEmbedding(rel_size, node_hidden, trainable=True)(val_input)
        coo_emb = TokenEmbedding(coo_size, coo_hidden, trainable=True)(val_input)

        geo_loss_input = Input(shape=(None, 1), name="geo_loss_input")  # geo_loss 作为输入

        def avg(tensor, size):
            adj = K.cast(K.squeeze(tensor[0], axis=0), dtype="int64")
            adj = tf.SparseTensor(indices=adj, values=tf.ones_like(adj[:, 0], dtype='float32'),
                                  dense_shape=(node_size, size))
            adj = tf.sparse_softmax(adj)
            return tf.sparse_tensor_dense_matmul(adj, tensor[1])

        opt = [rel_emb, coo_emb, adj_input, index_input, val_input, t_index_input]
        ent_feature = Lambda(avg, arguments={'size': node_size})([ent_adj, ent_emb])
        rel_feature = Lambda(avg, arguments={'size': rel_size})([rel_adj, rel_emb])
        coo_feature = Lambda(avg, arguments={'size': coo_size})([coo_adj, coo_emb])

        encoder = TNR_GraphAttention(node_size, activation="relu",
                                     rel_size=rel_size,
                                     coo_size=coo_size,
                                     depth=depth,
                                     attn_heads=n_attn_heads,
                                     quadruples_size=quadruples_size,
                                     attn_heads_reduction='average',
                                     dropout_rate=dropout_rate)
        out_feature = Concatenate(-1)([encoder([ent_feature] + opt), encoder([coo_feature] + opt)])
        out_feature = Dropout(dropout_rate)(out_feature)

        alignment_input = Input(shape=(None, 4))
        find = Lambda(lambda x: K.gather(reference=x[0], indices=K.cast(K.squeeze(x[1], axis=0), 'int32')))(
            [out_feature, alignment_input])

        def align_loss(tensor):
            def l1(ll, rr):
                return K.sum(K.abs(ll - rr), axis=-1, keepdims=True)

            l, r, fl, fr = [tensor[:, 0, :], tensor[:, 1, :], tensor[:, 2, :], tensor[:, 3, :]]
            loss = K.relu(gamma + l1(l, r) - l1(l, fr)) + K.relu(gamma + l1(l, r) - l1(fl, r))
            return K.sum(loss, keepdims=True) / batch_size  # 注意这里使用 Keras 的 sum 而不是 tf.reduce_sum

        def total_loss(inputs):
            tensor, geo_loss = inputs  # 拆分输入

            def l1(ll, rr):
                return K.sum(K.abs(ll - rr), axis=-1, keepdims=True)

            l, r, fl, fr = [tensor[:, 0, :], tensor[:, 1, :], tensor[:, 2, :], tensor[:, 3, :]]
            loss = K.relu(gamma + l1(l, r) - l1(l, fr)) + K.relu(gamma + l1(l, r) - l1(fl, r))
            align_loss = K.sum(loss, keepdims=True) / node_size
            total_loss = align_loss + 0.1 * tf.stop_gradient(geo_loss)
            return total_loss

        # 使用 Lambda 层封装 total_loss
        # loss_layer = Lambda(total_loss)(find)
        loss_layer = Lambda(total_loss)([find, geo_loss_input])

        # 对 loss 进行进一步处理
        b = 0.01
        adjusted_loss = Lambda(lambda x: K.abs(x - b) + b)(loss_layer)

        # 确保输出的是 Keras 层的输出
        inputs = [adj_input, index_input, val_input, rel_adj, ent_adj, t_index_input, coo_adj, alignment_input, geo_loss_input]
        train_model = keras.Model(inputs=inputs, outputs=loss_layer)

        # 编译模型
        train_model.compile(loss=lambda y_true, y_pred: y_pred, optimizer='rmsprop')

        # 特征模型
        feature_model = keras.Model(inputs=inputs[:-2], outputs=out_feature)
        return train_model, feature_model

    '''
            def align_loss(tensor):
                def l1(ll, rr):
                    return K.sum(K.abs(ll - rr), axis=-1, keepdims=True)

                l, r, fl, fr = [tensor[:, 0, :], tensor[:, 1, :], tensor[:, 2, :], tensor[:, 3, :]]
                loss = K.relu(gamma + l1(l, r) - l1(l, fr)) + K.relu(gamma + l1(l, r) - l1(fl, r))
                return tf.reduce_sum(loss, keep_dims=True) / (batch_size)

            loss = Lambda(align_loss)(find)

            inputs = [adj_input, index_input, val_input, rel_adj, ent_adj, t_index_input, coo_adj]
            train_model = keras.Model(inputs=inputs + [alignment_input], outputs=loss)
            train_model.compile(loss=lambda y_true, y_pred: y_pred, optimizer=keras.optimizers.rmsprop(lr))

            feature_model = keras.Model(inputs=inputs, outputs=out_feature)
    '''

    # 初始化模型
    model, get_emb = get_trgat(dropout_rate=dropout, node_size=node_size, rel_size=rel_size, coo_size=coo_size,
                               n_attn_heads=1, lr=lr,
                               depth=depth, gamma=gamma, node_hidden=dim, rel_hidden=dim,
                               coo_hidden=dim, quadruples_size=quadruples_size)
    model.summary()
    initial_weights = model.get_weights()

    rest_set_1 = [e1 for e1, e2 in dev_pair]
    rest_set_2 = [e2 for e1, e2 in dev_pair]
    np.random.shuffle(rest_set_1)
    np.random.shuffle(rest_set_2)

    epoch = 50

    for turn in range(5):
        print("iteration %d start." % turn)
        for i in range(epoch):
            #train_set = get_train_set()
            #print(train_set)
            train_set = get_train_set_from_gan()
            geo_loss = D_loss(train_set)
            geo_loss_input = np.array([[geo_loss]])
            inputs = [adj_matrix, r_index, r_val, rel_matrix, ent_matrix, coo_index, coo_matrix, train_set, geo_loss_input]

            inputs = [np.expand_dims(item, axis=0) for item in inputs]

            model.train_on_batch(inputs, np.zeros((1, 1)))

            if i % 50 == 49:
                CSLS_test()

# 运行主函数
if __name__ == '__main__':
    main()

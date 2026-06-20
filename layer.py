from __future__ import absolute_import

from keras import activations, constraints, initializers, regularizers
from keras import backend as K
from keras.layers import Layer, Dropout, LeakyReLU
import tensorflow as tf
import numpy as np

'''定义了一个自定义的图注意力网络层 TNR_GraphAttention，继承自 Keras 的 Layer 类'''


class TNR_GraphAttention(Layer):
    '''
    初始化函数定义了层的超参数，如节点数量node_size、关系数量rel_size、空间数量coo_size、四元组数量quadruples_size、深度depth、是否使用权重use_w、
    注意力头数量attn_heads、注意力头的合并方式attn_heads_reduction（concat 或 average）、dropout 率dropout_rate、激活函数activation、
    是否使用偏置use_bias、各种初始化器、正则化器和约束等。
    '''

    def __init__(self,
                 node_size,
                 rel_size,
                 coo_size,
                 quadruples_size,
                 depth=1,
                 use_w=False,
                 attn_heads=1,
                 attn_heads_reduction='concat',  # {'concat', 'average'}
                 dropout_rate=0.3,
                 activation=None,
                 use_bias=False,
                 kernel_initializer='glorot_uniform',
                 bias_initializer='zeros',
                 attn_kernel_initializer='glorot_uniform',
                 kernel_regularizer=None,
                 bias_regularizer=None,
                 attn_kernel_regularizer=None,
                 activity_regularizer=None,
                 kernel_constraint=None,
                 bias_constraint=None,
                 attn_kernel_constraint=None,
                 **kwargs):
        if attn_heads_reduction not in {'concat', 'average'}:  # 检查 attn_heads_reduction 参数是否有效。
            raise ValueError('Possbile reduction methods: concat, average')
        self.node_size = node_size
        self.rel_size = rel_size
        self.coo_size = coo_size
        self.quadruples_size = quadruples_size
        self.attn_heads = attn_heads  # Number of attention heads (K in the paper)
        self.attn_heads_reduction = attn_heads_reduction  # Eq. 5 and 6 in the paper
        self.dropout_rate = dropout_rate  # Internal dropout rate
        self.activation = activations.get(activation)  # Eq. 4 in the paper
        self.use_bias = use_bias
        self.use_w = use_w
        self.depth = depth

        self.kernel_initializer = initializers.get(kernel_initializer)
        self.bias_initializer = initializers.get(bias_initializer)
        self.attn_kernel_initializer = initializers.get(attn_kernel_initializer)

        self.kernel_regularizer = regularizers.get(kernel_regularizer)
        self.bias_regularizer = regularizers.get(bias_regularizer)
        self.attn_kernel_regularizer = regularizers.get(attn_kernel_regularizer)
        self.activity_regularizer = regularizers.get(activity_regularizer)

        self.kernel_constraint = constraints.get(kernel_constraint)
        self.bias_constraint = constraints.get(bias_constraint)
        self.attn_kernel_constraint = constraints.get(attn_kernel_constraint)
        self.supports_masking = False

        self.biases = []
        self.attn_kernels = []
        self.gat_kernels = []
        self.interfaces = []
        self.gate_kernels = []

        super(TNR_GraphAttention, self).__init__(**kwargs)

    # 创建层需要的权重，包括节点间、节点与空间间的注意力权重。
    def build(self, input_shape):
        assert len(input_shape) >= 2  # 断言输入的形状长度至少为 2，以确保输入数据的正确性
        node_F = input_shape[0][-1]
        rel_F = input_shape[1][-1]
        coo_F = input_shape[2][-1]  # 获取输入特征的最后一个维度大小。node_F 表示节点特征的维度，rel_F 表示关系特征的维度，coo_F 表示空间特征的维度。
        self.ent_F = node_F
        ent_F = self.ent_F  # 将 node_F 保存为实例属性 ent_F，并赋值给局部变量 ent_F

        for l in range(self.depth):  # 开始循环，创建多层注意力机制。self.depth 表示网络的深度，每层会初始化不同的注意力权重

            self.attn_kernels.append([])  # 初始化一个空列表，用于存储每一层的注意力权重。
            for head in range(self.attn_heads):  # 内层循环，针对每个注意力头（attn_heads）进行权重初始化。
                '''
                添加自注意力权重 attn_kernel。权重的形状为 (3*node_F, 1)，
                表示结合了三个特征（当前节点、邻居节点、关系特征）的权重。
                使用初始化器、正则化器和约束器对权重进行初始化，
                并命名为 attn_kernel_self_{head}，其中 {head} 是当前注意力头的索引。
                '''
                attn_kernel = self.add_weight(shape=(3 * node_F, 1),
                                              initializer=self.attn_kernel_initializer,
                                              regularizer=self.attn_kernel_regularizer,
                                              constraint=self.attn_kernel_constraint,
                                              name='attn_kernel_self_{}'.format(head))
                # 添加空间注意力权重
                attn_kernel_coo = self.add_weight(shape=(3 * node_F, 1),
                                                   initializer=self.attn_kernel_initializer,
                                                   regularizer=self.attn_kernel_regularizer,
                                                   constraint=self.attn_kernel_constraint,
                                                   name='attn_kernel_coo_{}'.format(head))

                self.attn_kernels[l].append([attn_kernel,
                                             attn_kernel_coo])  # 将 attn_kernel 和 attn_kernel_coo 作为一个列表添加到 self.attn_kernels 中。这样，每一层（l）的每个注意力头（head）都会有对应的权重。

        self.built = True  # 设置 self.built 为 True，表示权重已经初始化完毕，层已构建完成。

    def call(self, inputs):  # 接受输入张量 inputs，用来定义层的前向传播逻辑的
        outputs = []
        features = inputs[0]
        rel_emb = inputs[1]
        coo_emb = inputs[2]
        adj = tf.SparseTensor(K.cast(K.squeeze(inputs[3], axis=0), dtype="int64"),  # 将 inputs[3] 转换为稀疏张量 adj
                              K.ones_like(inputs[3][0, :, 0]), (self.node_size, self.node_size))
        sparse_indices = tf.squeeze(inputs[4], axis=0)
        sparse_val = tf.squeeze(inputs[5], axis=0)
        t_sparse_indices = tf.squeeze(inputs[6], axis=0)  # 将 inputs[6] 去掉第一个维度，并赋值给 t_sparse_indices

        outputs.append(features)
        features = self.activation(features)

        for l in range(self.depth):
            features_list = []
            for head in range(self.attn_heads):
                attention_kernel = self.attn_kernels[l][head]  # 对于每个注意力头（attn_heads），获取对应的 attention_kernel

                rels_sum = tf.SparseTensor(indices=sparse_indices, values=sparse_val,
                                           dense_shape=(self.quadruples_size, self.rel_size))
                rels_sum = tf.sparse_tensor_dense_matmul(rels_sum, rel_emb)  # 创建一个稀疏张量 rels_sum，并将其与 rel_emb 相乘，得到稠密张量。
                neighs = K.gather(features, adj.indices[:, 1])
                selfs = K.gather(features, adj.indices[:, 0])  # 从 features 中根据 adj.indices 提取邻居节点和自身节点的特征。
                rels_sum = tf.nn.l2_normalize(rels_sum, 1)
                bias = tf.reduce_sum(neighs * rels_sum, 1, keepdims=True) * rels_sum
                neighs = neighs - 2 * bias  # 对 rels_sum 进行 L2 归一化。计算邻居节点的偏差并更新邻居特征。
                att = K.squeeze(K.dot(K.concatenate([selfs, neighs, rels_sum]), attention_kernel[0]), axis=-1)
                att = tf.SparseTensor(indices=adj.indices, values=att,
                                      dense_shape=adj.dense_shape)  # 将 selfs、neighs 和 rels_sum 连接起来，并与 attention_kernel 相乘得到注意力权重 att，然后将其转换为稀疏张量。

                coos_sum = tf.SparseTensor(indices=t_sparse_indices, values=sparse_val,
                                            dense_shape=(self.quadruples_size, self.coo_size))
                coos_sum = tf.sparse_tensor_dense_matmul(coos_sum,
                                                          coo_emb)  # 创建一个稀疏张量 coos_sum，并将其与 coo_emb 相乘，得到稠密张量。
                coos_neighs = K.gather(features, adj.indices[:, 1])
                coos_sum = tf.nn.l2_normalize(coos_sum, 1)
                coos_bias = tf.reduce_sum(coos_neighs * coos_sum, 1, keepdims=True) * coos_sum
                coos_neighs = coos_neighs - 2 * coos_bias  # 从 features 中根据 adj.indices 提取空间邻居节点的特征。对 coos_sum 进行 L2 归一化。计算空间邻居节点的偏差并更新空间邻居特征。
                coos_att = K.squeeze(K.dot(K.concatenate([selfs, neighs, coos_sum]), attention_kernel[1]), axis=-1)
                coos_att = tf.SparseTensor(indices=adj.indices, values=coos_att,
                                            dense_shape=adj.dense_shape)  # 将 selfs、neighs 和 coos_sum 连接起来，并与 attention_kernel 相乘得到空间注意力权重 coos_att，然后将其转换为稀疏张量。

                #               att = tf.sparse_add(att, coos_att)
                att = tf.sparse_softmax(att)
                coos_att = tf.sparse_softmax(coos_att)  # 对 att 和 coos_att 进行稀疏 softmax 归一化。

                new_features = tf.segment_sum(neighs * K.expand_dims(att.values, axis=-1),
                                              adj.indices[:, 0]) + tf.segment_sum(
                    coos_neighs * K.expand_dims(coos_att.values, axis=-1), adj.indices[:,
                                                                             0])  # 计算新的特征 new_features，将注意力权重 att.values 和 coos_att.values 应用于 neighs 和 coos_neighs，然后根据节点索引进行求和
                features_list.append(new_features)

            # 根据 attn_heads_reduction 的值决定是否连接（concat）或平均（average）所有注意力头的输出特征。
            if self.attn_heads_reduction == 'concat':
                features = K.concatenate(features_list)  # (N x KF')
            else:
                features = K.mean(K.stack(features_list), axis=0)

            features = self.activation(features)
            outputs.append(features)

        outputs = K.concatenate(outputs)
        return outputs  # 将所有层的输出特征连接起来并返回。

    def compute_output_shape(self, input_shape):
        node_shape = self.node_size, (input_shape[0][-1]) * (self.depth + 1)
        return node_shape  # 计算输出形状 node_shape。返回节点数量和特征维度（考虑所有层的输出）。
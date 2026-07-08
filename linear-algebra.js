/**
 * ============================================================
 *  人脸识别中的线性代数
 *  Linear Algebra in Face Recognition
 * ============================================================
 *
 *  本文件包含人脸识别系统中所有与线性代数相关的核心逻辑，
 *  是写给正在学线性代数的你 —— 希望你能看到线性代数是多么酷。
 *
 *  四大核心概念：
 *    1. 向量 (Vector)             → 人脸描述符 (128维)
 *    2. 范数 (Norm)              → ||v|| = √(v·v)
 *    3. 欧氏距离 (L2 Distance)    → 比较两张脸有多像
 *    4. 余弦相似度 (Cosine Sim)   → 比较两张脸的相似程度
 *    5. 最近邻匹配 (k-NN)         → 在已知人脸中找最像的那个
 *
 *  你可以打开浏览器控制台直接调用这些函数做实验！
 *
 *  ------------
 *  前置知识速览
 *  ------------
 *
 *  【向量】
 *  人脸经过 AI 模型处理后，被压缩成一个 128 维的向量（Float32Array）。
 *  这个向量就是"人脸描述符"(face descriptor)。
 *  两张脸如果很像，它们的描述符向量在 128 维空间里就挨得很近。
 *
 *  【范数 — 向量的长度】
 *  ||v|| = √(v₁² + v₂² + ... + v₁₂₈²)
 *  就好比勾股定理的 128 维版本。一个向量的"大小"。
 *
 *  【欧氏距离 — 两个向量有多远】
 *  d(a,b) = ||a - b|| = √( (a₁-b₁)² + (a₂-b₂)² + ... + (a₁₂₈-b₁₂₈)² )
 *  人脸识别最核心的操作：算两张脸的 128 维向量之间的欧氏距离。
 *  距离越小 → 越像同一个人；距离越大 → 越不像。
 *
 *  【余弦相似度 — 两个向量的方向有多一致】
 *  cos(a,b) = (a·b) / (||a|| × ||b||)
 *  范围 [-1, 1]，越接近 1 越相似。与欧氏距离不同，它只看方向不看大小。
 *
 *  【最近邻匹配 (k-NN)】
 *  给定一个待识别的人脸向量，在已知人脸库中找到距离最小的那个。
 *  如果最小距离超过阈值，判定为陌生人。
 * ============================================================
 */

// =============================================================
//  一、向量基础运算
// =============================================================

/**
 * 向量减法: a - b
 * 对应线性代数: a⃗ - b⃗
 *
 * @param {Float32Array} a - 向量 a
 * @param {Float32Array} b - 向量 b
 * @returns {Float32Array} a - b
 *
 * 例如:
 *   sub([5, 3, 2], [2, 1, 1]) → [3, 2, 1]
 */
function sub(a, b) {
    const result = new Float32Array(a.length);
    for (let i = 0; i < a.length; i++) {
        result[i] = a[i] - b[i];
    }
    return result;
}

/**
 * 向量点积 (内积): a · b
 * 对应线性代数: a⃗ · b⃗ = Σ aᵢbᵢ
 *
 * @param {Float32Array} a - 向量 a
 * @param {Float32Array} b - 向量 b
 * @returns {number} 点积结果
 *
 * 例如:
 *   dot([1, 2, 3], [4, 5, 6]) → 1×4 + 2×5 + 3×6 = 32
 *
 * 在机器学习中，点积用于衡量两个向量的"共同方向"有多大。
 */
function dot(a, b) {
    let sum = 0;
    for (let i = 0; i < a.length; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

/**
 * 向量范数 (L2 范数 / 欧氏范数): ||v||₂
 * 对应线性代数: ||v⃗|| = √(Σ vᵢ²)
 *
 * 这就是 128 维空间里的"勾股定理"。
 *
 * @param {Float32Array} v - 向量
 * @returns {number} 向量的 L2 范数
 *
 * 例如: norm([3, 4]) → √(9 + 16) = 5
 */
function norm(v) {
    return Math.sqrt(dot(v, v));
}

/**
 * 向量归一化: v / ||v||
 * 把向量缩放到单位长度（即 ||v|| = 1）
 *
 * @param {Float32Array} v - 向量
 * @returns {Float32Array} 归一化后的向量
 *
 * 归一化后，所有向量都落在 128 维单位球面上。
 * 此时欧氏距离和余弦相似度是等价的。
 */
function normalize(v) {
    const n = norm(v);
    const result = new Float32Array(v.length);
    for (let i = 0; i < v.length; i++) {
        result[i] = v[i] / n;
    }
    return result;
}

// =============================================================
//  二、距离与相似度 — 人脸识别的核心
// =============================================================

/**
 * 欧氏距离 (L2 Distance)
 * d(a,b) = ||a - b||₂ = √(Σ (aᵢ - bᵢ)²)
 *
 * 这是人脸识别中最核心的操作！
 * 每次识别都等于问：这 128 维向量离哪个已知的人脸向量最近？
 *
 * @param {Float32Array} a - 待识别人脸描述符
 * @param {Float32Array} b - 已注册人脸描述符
 * @returns {number} 欧氏距离 (越小越像)
 *
 * 一般经验值 (on face-api.js descriptor)：
 *   - < 0.4 : 几乎肯定是同一个人
 *   - 0.4~0.6 : 可能同一个人
 *   - > 0.6 : 可能是不同人
 *   (阈值设为我们系统的 0.5)
 *
 *  为什么是欧氏距离？
 *  因为神经网络输出的人脸描述符是 L2 归一化过的，
 *  欧氏距离在这个空间里天然适合比较"像不像"。
 */
function euclideanDistance(a, b) {
    let sumSq = 0;
    for (let i = 0; i < a.length; i++) {
        const diff = a[i] - b[i];
        sumSq += diff * diff;
    }
    return Math.sqrt(sumSq);
}

/**
 * 余弦相似度
 * cos(a,b) = (a·b) / (||a|| × ||b||)
 *
 * 度量的是两个向量的"方向"有多一致，和向量长度无关。
 * 值域 [-1, 1]，1 = 完全相同方向，-1 = 完全相反，0 = 正交。
 *
 * @param {Float32Array} a
 * @param {Float32Array} b
 * @returns {number} 余弦相似度 (越接近 1 越像)
 *
 * 欧氏距离 vs 余弦相似度：
 *   欧氏距离: "这两个向量在高维空间里挨得有多近" —— 关心位置
 *   余弦相似度: "这两个向量指向同一个方向吗" —— 关心方向
 *   在归一化向量上，两者是等价的。
 */
function cosineSimilarity(a, b) {
    return dot(a, b) / (norm(a) * norm(b));
}

/**
 * 余弦距离
 * 把相似度转换为距离: d = 1 - cos(a, b)
 * 值域 [0, 2]，0 = 完全相同，2 = 完全相反。
 */
function cosineDistance(a, b) {
    return 1 - cosineSimilarity(a, b);
}

// =============================================================
//  三、最近邻匹配 (1-NN with threshold)
// =============================================================

/**
 * 最近邻匹配 — 人脸识别的完整算法
 *
 * 数学模型：
 *   给定查询向量 q（当前画面中检测到的人脸描述符），
 *   在已知人脸库 P = {p₁, p₂, ..., pₙ} 中，
 *   找到 argmin d(q, pᵢ)。
 *
 *   如果 min d < threshold → 识别为该人
 *   如果 min d ≥ threshold → 陌生人
 *
 * @param {Float32Array} query       - 待识别人脸描述符 (128维向量)
 * @param {Array<{name: string, descriptors: Float32Array[]}>} pool - 已知人脸库
 * @param {number} threshold         - 距离阈值 (默认 0.5)
 * @returns {{ label: string, distance: number }}
 *
 * 复杂度分析：
 *   O(n × m × d) 其中 n=注册人数, m=每人平均样本数, d=128
 *   所以我们把 RECOGNITION_INTERVAL 设成 600ms 而不是每帧都做。
 */
function findNearestNeighbor(query, pool, threshold) {
    if (!pool || pool.length === 0) {
        return { label: 'unknown', distance: 1 };
    }

    let bestLabel = 'unknown';
    let bestDist = Infinity;

    // 遍历每一个已注册的人
    for (const person of pool) {
        // 遍历这个人的每一个样本描述符
        for (const desc of person.descriptors) {
            const dist = euclideanDistance(query, desc);
            if (dist < bestDist) {
                bestDist = dist;
                bestLabel = person.name;
            }
        }
    }

    // 如果最近的都比阈值远 → 陌生人
    if (bestDist > threshold) {
        return { label: 'unknown', distance: bestDist };
    }

    return { label: bestLabel, distance: bestDist };
}

/**
 * 批量匹配 — 一次匹配多张检测到的人脸
 *
 * @param {Float32Array[]} queries       - 当前帧所有人脸描述符
 * @param {Array<{name: string, descriptors: Float32Array[]}>} pool
 * @param {number} threshold
 * @returns {Array<{label: string, distance: number}>}
 */
function matchAll(queries, pool, threshold) {
    return queries.map(q => findNearestNeighbor(q, pool, threshold));
}

// =============================================================
//  四、描述符存储管理
// =============================================================

/**
 * 创建一个人脸描述符存储管理器
 *
 * 每个人脸描述符是一个 128 维 Float32Array。
 * 每注册一次就存一个向量，同一个人可以有多张不同角度/光线的向量
 * （这就叫"向量数据库"的雏形）。
 *
 * @param {string} storageKey - localStorage 键名
 * @returns 描述符管理器对象
 */
function createDescriptorStore(storageKey) {
    /**
     * 内部数据结构:
     *   [
     *     { name: "Alice", descriptors: [Float32Array(128), Float32Array(128), ...] },
     *     { name: "Bob",   descriptors: [Float32Array(128)] },
     *     ...
     *   ]
     */
    let pool = [];

    function load() {
        try {
            const raw = localStorage.getItem(storageKey);
            if (raw) {
                const data = JSON.parse(raw);
                pool = data.map(item => ({
                    name: item.name,
                    descriptors: item.descriptors.map(d => new Float32Array(d))
                }));
            } else {
                pool = [];
            }
        } catch (e) {
            pool = [];
        }
        return pool;
    }

    function save() {
        const data = pool.map(item => ({
            name: item.name,
            descriptors: item.descriptors.map(d => Array.from(d))
        }));
        localStorage.setItem(storageKey, JSON.stringify(data));
    }

    /**
     * 添加一个人脸向量
     * @param {string} name - 人名
     * @param {Float32Array} descriptor - 128维描述符向量
     */
    function add(name, descriptor) {
        const existing = pool.find(p => p.name === name);
        if (existing) {
            // 同一个人最多存 10 个样本向量（不同角度/光线）
            if (existing.descriptors.length >= 10) {
                existing.descriptors.shift();
            }
            existing.descriptors.push(new Float32Array(descriptor));
        } else {
            pool.push({ name, descriptors: [new Float32Array(descriptor)] });
        }
        save();
    }

    function remove(name) {
        pool = pool.filter(p => p.name !== name);
        save();
    }

    function getAll() { return pool; }

    function count() { return pool.length; }

    function clear() {
        pool = [];
        localStorage.removeItem(storageKey);
    }

    // 初始化：从 localStorage 读取
    load();

    return { load, add, remove, getAll, count, clear };
}

// src/ml.js
import * as tf from "@tensorflow/tfjs";

// 1. Basic ML: Logistic Regression (binary classification)
export async function logisticRegressionDemo(xVal = 2.5) {
  const xs = tf.tensor2d([[1], [2], [3], [4]]);
  const ys = tf.tensor2d([[0], [0], [1], [1]]);

  const model = tf.sequential();
  model.add(tf.layers.dense({ units: 1, inputShape: [1], activation: "sigmoid" }));

  model.compile({
    optimizer: tf.train.sgd(0.1),   // Optimizer
    loss: "binaryCrossentropy",     // Loss
  });

  await model.fit(xs, ys, { epochs: 50 });
  const pred = model.predict(tf.tensor2d([[xVal]]));
  return pred.dataSync()[0];
}

// 2. Deep Learning: XOR Problem
export async function deepLearningDemo(input = [1, 1]) {
  const model = tf.sequential();
  model.add(tf.layers.dense({ units: 8, inputShape: [2], activation: "relu" }));
  model.add(tf.layers.dense({ units: 1, activation: "sigmoid" }));

  model.compile({ optimizer: tf.train.adam(), loss: "binaryCrossentropy" });

  const xs = tf.tensor2d([[0,0],[0,1],[1,0],[1,1]]);
  const ys = tf.tensor2d([[0],[1],[1],[0]]);

  await model.fit(xs, ys, { epochs: 100 });
  const pred = model.predict(tf.tensor2d([input]));
  return pred.dataSync()[0];
}

// 3. Transformer Encoder (toy version)
// 3. Transformer Encoder (toy version without built-in multiHeadAttention)
export function transformerEncoderDemo() {
    // Fake input [batch=1, seq=5, features=4]
    const input = tf.randomNormal([1, 5, 4]);
  
    // Linear projection (Dense layer)
    const dense = tf.layers.dense({ units: 4, activation: "relu" });
    const projected = dense.apply(input);
  
    // Self-Attention (manual softmax weights)
    const scores = tf.matMul(projected, projected, false, true); // similarity
    const weights = tf.softmax(scores);
    const attended = tf.matMul(weights, projected);
  
    // Add & Norm (residual)
    const output = tf.add(projected, attended);
  
    return output.shape; // e.g., [1, 5, 4]
  }
  

// 4. Attention Demo (softmax weights)
export function attentionDemo(scores = [1.0, 2.0, 3.0]) {
  const s = tf.tensor1d(scores);
  const weights = tf.softmax(s);
  return Array.from(weights.dataSync());
}

// 5. Losses & Optimizers Demo
export function lossesAndOptimizersDemo() {
  const mse = tf.losses.meanSquaredError(tf.tensor1d([1, 2, 3]), tf.tensor1d([1.1, 1.9, 3.2]));
  const adam = tf.train.adam(0.01);

  return {
    mse: mse.dataSync()[0],
    optimizer: adam.getClassName()
  };
}

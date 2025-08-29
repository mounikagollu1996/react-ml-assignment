import React, { useState } from "react";
import { logisticRegressionDemo, deepLearningDemo, transformerEncoderDemo, attentionDemo, lossesAndOptimizersDemo } from "./ml";

function App() {
  const [output, setOutput] = useState("");

  return (
    <div style={{ padding: "20px", fontFamily: "Arial" }}>
      <h2>🧠 React ML Assignment Playground</h2>

      <button onClick={async () => setOutput("Logistic Regression: " + (await logisticRegressionDemo(2.5)).toFixed(3))}>
        Run Logistic Regression
      </button>

      <button onClick={async () => setOutput("Deep Learning (XOR): " + (await deepLearningDemo([0, 1])).toFixed(3))}>
        Run Deep Learning
      </button>

      <button onClick={() => setOutput("Transformer Encoder Output Shape: " + transformerEncoderDemo().join(" x "))}>
        Run Transformer Encoder
      </button>

      <button onClick={() => setOutput("Attention Weights: " + attentionDemo([2, 4, 6]).map(v => v.toFixed(3)).join(", "))}>
        Run Attention
      </button>

      <button onClick={() => {
        const res = lossesAndOptimizersDemo();
        setOutput(`Loss (MSE): ${res.mse.toFixed(3)}, Optimizer: ${res.optimizer}`);
      }}>
        Run Loss & Optimizer Demo
      </button>

      <h3 style={{ marginTop: "20px" }}>Output:</h3>
      <pre>{output}</pre>
    </div>
  );
}

export default App;

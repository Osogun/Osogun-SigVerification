// --- NumberSlider.js ---
import React from "react";

const NumberSlider = ({ value, onChange }) => {
  return (
    <div>
      <label>
        Grad-CAM Intensity:
        <input
          type="number"
          min={0}
          max={100}
          step={5}
          value={value}
          onChange={(e) => onChange(Number(e.target.value))}
          style={{ marginLeft: "10px", width: "20%" }}
        />
      </label>
      <br />
      <input
        type="range"
        min={0}
        max={100}
        step={5}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        style={{ width: "100%", marginTop: "20px" }}
      />
    </div>
  );
};

export default NumberSlider;

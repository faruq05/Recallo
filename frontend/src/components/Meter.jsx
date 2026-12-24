/** A bar that fills to `value` percent. */
export function Meter({ value, label, tone = "" }) {
  return (
    <div className={`meter ${tone}`} role="progressbar" aria-label={label} aria-valuenow={Math.round(value)} aria-valuemin={0} aria-valuemax={100}>
      <span style={{ "--value": value }} />
    </div>
  );
}

/** A ring that fills to `value` percent, with anything in the middle. */
export function Ring({ value, size = 76, width = 7, tone = "", children }) {
  const radius = (size - width) / 2;
  const around = 2 * Math.PI * radius;
  return (
    <div className="ring" style={{ width: size, height: size }}>
      <svg width={size} height={size} aria-hidden="true">
        <circle cx={size / 2} cy={size / 2} r={radius} strokeWidth={width} />
        {value > 0 && (
          <circle className={`arc ${tone}`} cx={size / 2} cy={size / 2} r={radius} strokeWidth={width}
            strokeDasharray={around} strokeDashoffset={around * (1 - value / 100)} style={{ "--around": around }} />
        )}
      </svg>
      <div>{children}</div>
    </div>
  );
}

/** An icon that works with a keyboard and a screen reader. */
export default function IconButton({ label, onClick, className = "", children, ...props }) {
  return (
    <button type="button" className={`icon-btn ${className}`} onClick={onClick} aria-label={label} title={label} {...props}>
      {children}
    </button>
  );
}

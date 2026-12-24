/** What a page shows when there is nothing yet, or when something went wrong. Buttons go in `children`. */
export default function EmptyState({ icon: Icon, title, text, children }) {
  return (
    <div className="empty rise">
      <span className="icon-tile big"><Icon size={34} strokeWidth={1.6} /></span>
      <h2>{title}</h2>
      {text && <p>{text}</p>}
      {children}
    </div>
  );
}

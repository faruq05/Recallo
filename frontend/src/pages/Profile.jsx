import { Link, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

export default function Profile() {
  const { user, signOut } = useAuth();
  const navigate = useNavigate();
  const rows = [
    ["Email", user.email],
    ["Display name", user.user_metadata?.full_name || "Not set"],
    ["Member since", new Date(user.created_at).toLocaleDateString()],
  ];
  return (
    <div className="page d-flex justify-content-center">
      <div className="profile-card p-4 w-100" style={{ maxWidth: 600 }}>
        <h2 className="text-center mb-2">User Profile</h2>
        <hr className="mb-4" />
        {rows.map(([label, value]) => (
          <div className="mb-3 d-flex justify-content-between gap-3" key={label}>
            <strong>{label}:</strong>
            <span className="text-end text-break">{value}</span>
          </div>
        ))}
        <div className="d-flex justify-content-between gap-2 mt-4">
          <Link to="/chat" className="btn btn-cs">Return to Chat</Link>
          <button type="button" className="btn btn-danger px-4" onClick={() => signOut().then(() => navigate("/signin"))}>
            Sign Out
          </button>
        </div>
      </div>
    </div>
  );
}

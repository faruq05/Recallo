import { Navigate, Outlet, useOutletContext } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import Spinner from "./Spinner";

export default function RequireAuth() {
  const { loading, user } = useAuth();
  const context = useOutletContext();
  if (loading) return <Spinner />;
  return user ? <Outlet context={context} /> : <Navigate to="/signin" replace />;
}

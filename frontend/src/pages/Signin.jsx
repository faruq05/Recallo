import { Navigate } from "react-router-dom";
import { Auth } from "@supabase/auth-ui-react";
import { ThemeSupa } from "@supabase/auth-ui-shared";
import Header from "../components/Header";
import Spinner from "../components/Spinner";
import { supabase } from "../lib/supabase";
import { useAuth } from "../context/AuthContext";

export default function SignIn() {
  const { loading, user, recovering } = useAuth();
  if (loading) return <Spinner />;
  if (user && !recovering) return <Navigate to="/chat" replace />;

  return (
    <div className="home-container">
      <Header />
      <div className="container hero">
        <div className="row justify-content-center">
          <div className="col-md-6 col-lg-4">
            <div className="p-4 shadow rounded bg-white auth-card">
              <Auth
                supabaseClient={supabase}
                appearance={{ theme: ThemeSupa }}
                view={recovering ? "update_password" : "sign_in"}
                providers={["google", "github"]}
                redirectTo={`${window.location.origin}/signin`}
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

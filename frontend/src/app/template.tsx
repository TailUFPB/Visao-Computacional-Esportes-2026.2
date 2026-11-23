/** Cada página entra como uma folha nova sendo posta na prancheta. */
export default function Template({ children }: { children: React.ReactNode }) {
  return <div className="page-in">{children}</div>;
}

-- Row-level security policies for kb_docs
-- Enable RLS so that only allowed operations are permitted

ALTER TABLE kb_docs ENABLE ROW LEVEL SECURITY;

-- Allow all users (including anonymous) to read kb_docs
CREATE POLICY allow_read_kb_docs ON kb_docs
    FOR SELECT
    TO public
    USING (true);

-- Deny all inserts, updates, and deletes by default to everyone except
-- database superusers. This keeps the table read-only from the client.
CREATE POLICY deny_write_kb_docs ON kb_docs
    FOR ALL
    TO public
    USING (false)
    WITH CHECK (false);
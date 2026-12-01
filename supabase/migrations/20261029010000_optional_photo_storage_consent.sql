update storage.buckets
set file_size_limit = 15728640,
    public = false,
    allowed_mime_types = array['image/jpeg', 'image/png', 'image/webp']
where id = 'dermavision-photos';

alter table public.dermavision_photos
    alter column consented_at drop not null;

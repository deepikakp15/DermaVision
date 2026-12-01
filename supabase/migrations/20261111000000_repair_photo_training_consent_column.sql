-- Repair deployments whose PostgREST schema cache lacks the photo consent column.
-- This does not rewrite or delete existing photo data.

begin;

do $$
begin
    if to_regclass('public.dermavision_photos') is null then
        raise exception 'The existing public.dermavision_photos table is missing';
    end if;
end;
$$;

alter table public.dermavision_photos
    add column if not exists training_consent_at timestamptz;

alter table public.dermavision_photos
    alter column training_consent_at drop not null;

notify pgrst, 'reload schema';

commit;
